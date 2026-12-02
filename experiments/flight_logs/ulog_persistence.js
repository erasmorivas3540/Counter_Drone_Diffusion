/*
 * Maneuver persistence of real UAV flights from PX4 ULog files.
 *
 * Runs unchanged in Node (for checking against pyulog on local files) and in a web page
 * (where the public PX4 logs are fetched from cdn.logs.px4.io and never saved), so that the
 * analysis needs only each log's bytes:
 *
 *   parseULog(arrayBuffer)  ->  time series of the topics below (topic instance 0)
 *   analyzeFlight(series)   ->  per-class summary: maneuver spread sigma_v, correlation time
 *                               tau_c, persistence length l = sigma_v * tau_c, and more
 *
 * Method. Horizontal velocity (vx, vy) from vehicle_local_position is kept only while the
 * vehicle is airborne (vehicle_land_detected.landed = false) with a valid horizontal position
 * and velocity estimate, and is resampled to a uniform 0.2 s grid (gaps over 1 s split the
 * record). Records are cut into segments of one flight-mode class (pilot-flown: Manual,
 * Altitude, Position, Position slow, Stabilized, Acro; mission: Mission) lasting at least 60 s.
 * Within each segment the mean velocity (the net drift) is removed; what remains is the
 * maneuver velocity u. Pooled over a flight's segments of one class:
 *     sigma_v^2 = <|u|^2> / 2                       (per horizontal component)
 *     C(k)      = <u(t) . u(t + k dt)> / <|u|^2>    (velocity autocorrelation)
 *     tau_c     = integral of C from 0 to its first zero (trapezoid rule)
 *     l         = sigma_v * tau_c
 *     MSD(k)    = <|X(t + k dt) - X(t) - (mean velocity) k dt|^2>   (maneuver displacement)
 * For an Ornstein-Uhlenbeck maneuver velocity, C(t) = exp(-t / tau_c), so these are the
 * sigma_v and tau_c of the paper's correlated-maneuver model, and D = sigma_v^2 tau_c.
 */

const ULOG_TYPE_SIZES = {
  int8_t: 1, uint8_t: 1, bool: 1, char: 1, int16_t: 2, uint16_t: 2, int32_t: 4, uint32_t: 4,
  float: 4, int64_t: 8, uint64_t: 8, double: 8,
};

const WANTED = {
  vehicle_local_position: ['timestamp', 'x', 'y', 'z', 'vx', 'vy', 'xy_valid', 'v_xy_valid'],
  vehicle_land_detected: ['timestamp', 'landed'],
  vehicle_status: ['timestamp', 'nav_state'],
  vehicle_gps_position: ['timestamp', 'fix_type'],
  sensor_gps: ['timestamp', 'fix_type'],
};

const PILOT_MODES = new Set([0, 1, 2, 6, 10, 15]);   // Manual, Altitude, Position, Position slow, Acro, Stabilized
const MISSION_MODES = new Set([3]);                 // Mission

function parseULog(buffer) {
  const view = new DataView(buffer);
  const bytes = new Uint8Array(buffer);
  const magic = String.fromCharCode(...bytes.slice(0, 4));
  if (magic !== 'ULog') throw new Error('not a ULog file');
  const decoder = new TextDecoder('utf-8');
  const formats = {};          // name -> [{type, name, arrayLen}]
  const sizeCache = {};
  const subs = {};             // msg_id -> {name, multi, fields: [[fieldName, offset, type]]}
  const out = {};
  for (const name of Object.keys(WANTED)) {
    out[name] = {};
    for (const f of WANTED[name]) out[name][f] = [];
  }

  function typeSize(type) {
    if (type in ULOG_TYPE_SIZES) return ULOG_TYPE_SIZES[type];
    if (type in sizeCache) return sizeCache[type];
    const fmt = formats[type];
    if (!fmt) throw new Error('unknown type ' + type);
    let s = 0;
    for (const f of fmt) s += typeSize(f.type) * f.arrayLen;
    sizeCache[type] = s;
    return s;
  }

  function fieldOffsets(name, wantedFields) {
    const fmt = formats[name];
    const res = [];
    let off = 0;
    for (const f of fmt) {
      if (wantedFields.includes(f.name) && f.arrayLen === 1 && f.type in ULOG_TYPE_SIZES) {
        res.push([f.name, off, f.type]);
      }
      off += typeSize(f.type) * f.arrayLen;
    }
    return res;
  }

  function read(type, pos) {
    switch (type) {
      case 'float': return view.getFloat32(pos, true);
      case 'double': return view.getFloat64(pos, true);
      case 'uint64_t': return Number(view.getBigUint64(pos, true));
      case 'int64_t': return Number(view.getBigInt64(pos, true));
      case 'uint32_t': return view.getUint32(pos, true);
      case 'int32_t': return view.getInt32(pos, true);
      case 'uint16_t': return view.getUint16(pos, true);
      case 'int16_t': return view.getInt16(pos, true);
      case 'uint8_t': case 'bool': case 'char': return view.getUint8(pos);
      case 'int8_t': return view.getInt8(pos);
      default: throw new Error('bad type ' + type);
    }
  }

  let pos = 16;
  const end = buffer.byteLength;
  while (pos + 3 <= end) {
    const size = view.getUint16(pos, true);
    const type = String.fromCharCode(view.getUint8(pos + 2));
    const body = pos + 3;
    if (body + size > end) break;                       // truncated tail
    if (type === 'F') {
      const text = decoder.decode(bytes.subarray(body, body + size));
      const colon = text.indexOf(':');
      const name = text.slice(0, colon);
      const fields = [];
      for (const item of text.slice(colon + 1).split(';')) {
        if (!item) continue;
        const sp = item.trim().split(' ');
        let t = sp[0];
        let n = 1;
        const m = t.match(/^(.*)\[(\d+)\]$/);
        if (m) { t = m[1]; n = parseInt(m[2], 10); }
        fields.push({type: t, name: sp[1], arrayLen: n});
      }
      formats[name] = fields;
    } else if (type === 'A') {
      const multi = view.getUint8(body);
      const msgId = view.getUint16(body + 1, true);
      const name = decoder.decode(bytes.subarray(body + 3, body + size));
      if (name in WANTED && multi === 0 && formats[name]) {
        subs[msgId] = {name, fields: fieldOffsets(name, WANTED[name])};
      }
    } else if (type === 'D') {
      const msgId = view.getUint16(body, true);
      const sub = subs[msgId];
      if (sub) {
        const rec = out[sub.name];
        for (const [fname, off, ftype] of sub.fields) {
          if (2 + off + ULOG_TYPE_SIZES[ftype] <= size) rec[fname].push(read(ftype, body + 2 + off));
          else rec[fname].push(NaN);
        }
      }
    }
    pos = body + size;
  }
  return out;
}

function stepLookup(tSrc, vSrc, t) {
  // value of a step signal (last value at or before t); before the first sample, the first value
  let lo = 0;
  let hi = tSrc.length - 1;
  if (hi < 0) return NaN;
  if (t < tSrc[0]) return vSrc[0];
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (tSrc[mid] <= t) lo = mid; else hi = mid - 1;
  }
  return vSrc[lo];
}

function analyzeFlight(series, opts = {}) {
  const dt = opts.dt || 0.2;
  const minSeg = opts.minSegment || 60;
  const maxLag = Math.round((opts.maxLagSeconds || 60) / dt);
  const lp = series.vehicle_local_position;
  const ld = series.vehicle_land_detected;
  const st = series.vehicle_status;
  const t = lp.timestamp.map(x => x / 1e6);
  if (t.length < 10) return {error: 'no local position'};
  const tLand = ld.timestamp.map(x => x / 1e6);
  const tStat = st.timestamp.map(x => x / 1e6);
  const flag = name => (lp[name].length === t.length ? lp[name] : t.map(() => 1));  // missing: assume valid
  const xyValid = flag('xy_valid');
  const vxyValid = flag('v_xy_valid');

  // uniform grid; each grid point gets interpolated velocity and the step-valued flags
  const grid = [];
  let j = 0;
  for (let tg = t[0]; tg <= t[t.length - 1]; tg += dt) {
    while (j + 1 < t.length && t[j + 1] <= tg) j++;
    if (j + 1 >= t.length) break;
    const t0 = t[j], t1 = t[j + 1];
    if (t1 - t0 > 1.0) { grid.push(null); continue; }   // gap: no sample
    const w = (tg - t0) / (t1 - t0);
    const valid = xyValid[j] && xyValid[j + 1] && vxyValid[j] && vxyValid[j + 1];
    const landed = tLand.length ? stepLookup(tLand, ld.landed, tg) : 0;
    const nav = tStat.length ? stepLookup(tStat, st.nav_state, tg) : -1;
    const cls = PILOT_MODES.has(nav) ? 'pilot' : (MISSION_MODES.has(nav) ? 'mission' : 'other');
    if (!valid || landed) { grid.push(null); continue; }
    grid.push({
      vx: lp.vx[j] + w * (lp.vx[j + 1] - lp.vx[j]), vy: lp.vy[j] + w * (lp.vy[j + 1] - lp.vy[j]),
      x: lp.x[j] + w * (lp.x[j + 1] - lp.x[j]), y: lp.y[j] + w * (lp.y[j + 1] - lp.y[j]), cls,
    });
  }

  // cut into segments of one class
  const segments = [];
  let cur = null;
  for (const g of grid) {
    if (g && Number.isFinite(g.vx) && Number.isFinite(g.vy) && g.cls !== 'other' && cur && cur.cls === g.cls) {
      cur.pts.push(g);
    } else {
      if (cur && cur.pts.length * dt >= minSeg) segments.push(cur);
      cur = (g && Number.isFinite(g.vx) && g.cls !== 'other') ? {cls: g.cls, pts: [g]} : null;
    }
  }
  if (cur && cur.pts.length * dt >= minSeg) segments.push(cur);

  const gps = series.sensor_gps.fix_type.length ? series.sensor_gps.fix_type : series.vehicle_gps_position.fix_type;
  const result = {gps_3d_fraction: gps.length ? gps.filter(v => v >= 3).length / gps.length : 0};
  for (const cls of ['pilot', 'mission']) {
    const segs = segments.filter(s => s.cls === cls);
    if (!segs.length) continue;
    const num = new Float64Array(maxLag + 1);
    const msdNum = new Float64Array(maxLag + 1);
    const cnt = new Float64Array(maxLag + 1);
    let n = 0, sumU2 = 0, driftSq = 0, speeds = [], extent = 0, path = 0;
    for (const s of segs) {
      const m = s.pts.length;
      let mx = 0, my = 0;
      for (const p of s.pts) { mx += p.vx; my += p.vy; }
      mx /= m; my /= m;
      driftSq += (mx * mx + my * my) * m;
      const ux = s.pts.map(p => p.vx - mx);
      const uy = s.pts.map(p => p.vy - my);
      const px = s.pts.map(p => p.x);
      const py = s.pts.map(p => p.y);
      for (let k = 0; k <= maxLag && k < m; k++) {
        let acc = 0, accd = 0;
        const sx = mx * k * dt, sy = my * k * dt;   // drift displacement over the lag
        for (let i = 0; i + k < m; i++) {
          acc += ux[i] * ux[i + k] + uy[i] * uy[i + k];
          const dx = px[i + k] - px[i] - sx, dy = py[i + k] - py[i] - sy;
          accd += dx * dx + dy * dy;
        }
        num[k] += acc;
        msdNum[k] += accd;
        cnt[k] += m - k;
      }
      for (let i = 0; i < m; i++) sumU2 += ux[i] * ux[i] + uy[i] * uy[i];
      n += m;
      for (const p of s.pts) speeds.push(Math.hypot(p.vx, p.vy));
      const xs = s.pts.map(p => p.x), ys = s.pts.map(p => p.y);
      extent = Math.max(extent, Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys));
      for (let i = 1; i < m; i++) path += Math.hypot(s.pts[i].x - s.pts[i - 1].x, s.pts[i].y - s.pts[i - 1].y);
    }
    const c0 = num[0] / cnt[0];
    const C = Array.from(num, (v, k) => (cnt[k] > 0 ? v / cnt[k] / c0 : NaN));
    let tau = 0, zero = null, eFold = null;
    for (let k = 1; k <= maxLag; k++) {
      if (!Number.isFinite(C[k])) break;
      if (eFold === null && C[k] < Math.exp(-1)) eFold = k * dt;
      if (C[k] <= 0) { zero = k * dt; tau += 0.5 * C[k - 1] * dt * (C[k - 1] / (C[k - 1] - C[k])); break; }
      tau += 0.5 * (C[k - 1] + C[k]) * dt;
    }
    speeds.sort((a, b) => a - b);
    const sigmaV = Math.sqrt(sumU2 / n / 2);
    result[cls] = {
      seconds: n * dt, segments: segs.length,
      sigma_v: sigmaV, tau_c: tau, tau_efold: eFold, first_zero: zero,
      ell: sigmaV * tau, D: sigmaV * sigmaV * tau,
      drift_speed_rms: Math.sqrt(driftSq / n),
      speed_median: speeds[Math.floor(speeds.length / 2)],
      speed_p90: speeds[Math.floor(0.9 * (speeds.length - 1))],
      extent_m: extent, path_m: path,
      C_at: Object.fromEntries([1, 2, 5, 10, 20, 30].map(s => [s, C[Math.round(s / dt)]])),
      // per-lag curves (lag k dt): velocity covariance <u(t).u(t+k dt)> in m^2/s^2, mean squared
      // maneuver displacement (drift removed) in m^2, and the number of pairs behind each value
      cov: Array.from(num, (v, k) => (cnt[k] > 0 ? v / cnt[k] : null)),
      msd: Array.from(msdNum, (v, k) => (cnt[k] > 0 ? v / cnt[k] : null)),
      cnt: Array.from(cnt),
    };
  }
  return result;
}

if (typeof module !== 'undefined' && module.exports) {
  module.exports = {parseULog, analyzeFlight, WANTED, PILOT_MODES, MISSION_MODES};
}
