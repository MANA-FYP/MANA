// The game's map (with game.html): a minimap that turns with the chair, the next-turn banner over
// it, and a full-screen map (Tab or G) with every floor, the places, the route and a search box.
// Click a place or a point on any floor to set the destination; "Go" lets MANA drive the route.
// The server (game_node + mana_sim/game_map.py) plans the route and sends it in the state:
// route [{kind, level, to_level, pts, dist_m | cost_s, to}], nav {goal, state, auto, leg_i,
// dist_m, eta_s, next, turn}. To the server: {t: "goto", goto: {place} | {level, x, y} | "cancel"},
// {t: "auto", auto: bool}. Nothing is loaded from outside: the floor plans come from map/<k>.png.
"use strict";
const MapUI = (() => {
  const C = {
    floor: [37, 51, 74], wall: [160, 176, 199], solid: [12, 17, 30],
    route: "#c084fc", routeDim: "rgba(192,132,252,.35)", casing: "#2e1065",
    pin: "#facc15", me: "#22c55e", meOff: "#ef4444", people: "#f472b6", drop: "#fb923c",
  };
  const ICON = {  // badge colour and glyph of each kind of place
    room: ["#334155", "room"], lab: ["#0f766e", "flask"], staff: ["#92400e", "person"], lift: ["#0284c7", "lift"],
    stairs: ["#d97706", "stairs"], toilets: ["#7c3aed", "WC"], lobby: ["#059669", "i"],
    entrance: ["#059669", "door"], ramp: ["#0d9488", "ramp"], crossing: ["#475569", "zebra"],
    bus: ["#dc2626", "BUS"], parking: ["#2563eb", "P"], bike: ["#16a34a", "bike"],
    park: ["#15803d", "tree"], roof: ["#64748b", "roof"], corridor: null,
  };
  let M = null, st = null, send = () => {}, dpr = 1;
  const art = {};  // level: {canvas, occ, w, h} once its plan is drawn
  const $ = (id) => document.getElementById(id);
  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
  const floorName = (k) => (M && M.levels[k] ? M.levels[k].name : `level ${k}`);
  const floorShort = (k) => { const n = floorName(k); return n.startsWith("floor ") ? n.slice(6) : n === "roof" ? "R" : n; };
  const cap = (s) => (s ? s[0].toUpperCase() + s.slice(1) : s);

  // ---- the floor plans: free floor, walls (occupied next to free), the rest solid; unknown: none
  function levelArt(k) {
    if (art[k]) return art[k];
    const a = (art[k] = { ready: false });
    const img = new Image();
    img.onload = () => {
      const w = img.naturalWidth, h = img.naturalHeight, n = w * h;
      const c = document.createElement("canvas"); c.width = w; c.height = h;
      const g = c.getContext("2d", { willReadFrequently: true });
      g.drawImage(img, 0, 0);
      const d = g.getImageData(0, 0, w, h).data, occ = new Uint8Array(n), cls = new Uint8Array(n);
      for (let j = 0, i = 0; j < n; j++, i += 4) occ[j] = d[i] > 230 ? 0 : d[i] < 100 ? 1 : 2;
      for (let j = 0; j < n; j++) {  // 0 none, 1 floor, 2 wall, 3 solid
        const v = occ[j];
        if (v !== 1) { cls[j] = v === 0 ? 1 : 0; continue; }
        const x = j % w, y = (j / w) | 0;
        let edge = false;
        for (let dy = -1; dy <= 1 && !edge; dy++) for (let dx = -1; dx <= 1; dx++) {
          const xx = x + dx, yy = y + dy;
          if (xx >= 0 && yy >= 0 && xx < w && yy < h && occ[yy * w + xx] === 0) { edge = true; break; }
        }
        cls[j] = edge ? 2 : 3;
      }
      const COL = [null, C.floor, C.wall, C.solid];
      const paint = (cv, cw, ch, at) => {
        const gg = cv.getContext("2d"), out = gg.createImageData(cw, ch), o = out.data;
        for (let j = 0; j < cw * ch; j++) { const col = COL[at(j % cw, (j / cw) | 0)]; if (col) { o[j * 4] = col[0]; o[j * 4 + 1] = col[1]; o[j * 4 + 2] = col[2]; o[j * 4 + 3] = 255; } }
        gg.putImageData(out, 0, 0);
      };
      paint(c, w, h, (x, y) => cls[y * w + x]);
      // half size, a wall kept wherever one of the four had one: walls stay visible zoomed out
      const mw = Math.ceil(w / 2), mh = Math.ceil(h / 2), mini = document.createElement("canvas"); mini.width = mw; mini.height = mh;
      const RANK = [0, 2, 3, 1];  // wall over floor over solid
      paint(mini, mw, mh, (x, y) => {
        let best = 0;
        for (let dy = 0; dy < 2; dy++) for (let dx = 0; dx < 2; dx++) {
          const xx = 2 * x + dx, yy = 2 * y + dy;
          if (xx < w && yy < h) { const c2 = cls[yy * w + xx]; if (RANK[c2] > RANK[best]) best = c2; }
        }
        return best;
      });
      Object.assign(a, { canvas: c, mini, occ, w, h, ready: true });
      drawMini(); big.dirty = true;
    };
    img.src = `map/${k}.png`;
    return a;
  }
  function freeAt(k, x, y) {  // true: free floor, false: a wall or off the plan, null: not loaded
    const a = art[k], L = M.levels[k];
    if (!a || !a.ready) return null;
    const c = Math.floor((x - L.origin[0]) / L.res), r = Math.floor(L.h - (y - L.origin[1]) / L.res);
    return c >= 0 && r >= 0 && c < a.w && r < a.h && a.occ[r * a.w + c] === 0;
  }

  // ---- a view: world (x east, y north, m) to canvas pixels; rot turns the world (minimap)
  function View(cx, cy, s, rot, x0, y0) {
    const c = Math.cos(rot), sn = Math.sin(rot);
    return {
      cx, cy, s, rot, x0, y0,
      pt: (wx, wy) => { const dx = wx - x0, dy = wy - y0; return [cx + (dx * c - dy * sn) * s, cy - (dx * sn + dy * c) * s]; },
      world: (px, py) => { const rx = (px - cx) / s, ry = -(py - cy) / s; return [x0 + rx * c + ry * sn, y0 - rx * sn + ry * c]; },
      ang: (a) => -(a + rot),  // a world heading as a canvas angle
    };
  }
  function drawPlan(g, v, k, alpha) {
    const a = levelArt(k), L = M.levels[k];
    if (!a.ready) return;
    g.save();
    g.globalAlpha = alpha;
    g.translate(v.cx, v.cy); g.scale(v.s, -v.s); g.rotate(v.rot); g.translate(-v.x0, -v.y0);
    const small = v.s * L.res < 0.8, res = small ? L.res * 2 : L.res;
    g.translate(L.origin[0], L.origin[1] + L.h * L.res); g.scale(res, -res);
    g.imageSmoothingEnabled = v.s * res < 1.5;
    g.drawImage(small ? a.mini : a.canvas, 0, 0);
    g.restore();
  }

  // ---- marks
  function chairArrow(g, x, y, ang, size, col, ghost) {
    g.save(); g.translate(x, y); g.rotate(ang); g.globalAlpha = ghost ? 0.45 : 1;
    if (!ghost) { g.fillStyle = "rgba(34,197,94,.18)"; g.beginPath(); g.arc(0, 0, size * 1.9, 0, 7); g.fill(); }
    g.beginPath(); g.moveTo(size * 1.25, 0); g.lineTo(-size * 0.85, size * 0.9); g.lineTo(-size * 0.4, 0); g.lineTo(-size * 0.85, -size * 0.9); g.closePath();
    g.fillStyle = col; g.strokeStyle = "#04130a"; g.lineWidth = 2.5; g.lineJoin = "round"; g.stroke(); g.fill();
    g.restore();
  }
  function pin(g, x, y, size, ghost, t) {
    g.save(); g.translate(x, y); g.globalAlpha = ghost ? 0.5 : 1;
    if (!ghost) {  // a pulse on the ground
      const p = ((t || 0) % 1600) / 1600;
      g.strokeStyle = `rgba(250,204,21,${0.6 * (1 - p)})`; g.lineWidth = 2;
      g.beginPath(); g.ellipse(0, 0, size * (0.5 + 1.4 * p), size * (0.25 + 0.7 * p), 0, 0, 7); g.stroke();
    }
    g.fillStyle = "rgba(0,0,0,.35)"; g.beginPath(); g.ellipse(0, 0, size * 0.45, size * 0.2, 0, 0, 7); g.fill();
    g.beginPath(); g.moveTo(0, 0);
    g.bezierCurveTo(-size * 0.2, -size * 0.6, -size * 0.75, -size * 1.0, -size * 0.75, -size * 1.5);
    g.arc(0, -size * 1.5, size * 0.75, Math.PI, 0);
    g.bezierCurveTo(size * 0.75, -size * 1.0, size * 0.2, -size * 0.6, 0, 0);
    g.fillStyle = C.pin; g.strokeStyle = "#3f2d00"; g.lineWidth = 2; g.fill(); g.stroke();
    g.fillStyle = "#3f2d00"; g.beginPath(); g.arc(0, -size * 1.5, size * 0.3, 0, 7); g.fill();
    g.restore();
  }
  function glyph(g, kind, r) {  // drawn round (0, 0), inside a badge of radius r
    const s = r / 10;
    g.strokeStyle = g.fillStyle = "#fff"; g.lineWidth = Math.max(1.4, 1.6 * s); g.lineCap = g.lineJoin = "round";
    const line = (pts) => { g.beginPath(); pts.forEach(([a, b], i) => (i ? g.lineTo(a * s, b * s) : g.moveTo(a * s, b * s))); g.stroke(); };
    const tri = (pts) => { g.beginPath(); pts.forEach(([a, b], i) => (i ? g.lineTo(a * s, b * s) : g.moveTo(a * s, b * s))); g.fill(); };
    switch (kind) {
      case "lift": tri([[-4, -1], [0, -6], [4, -1]]); tri([[-4, 1], [0, 6], [4, 1]]); break;
      case "stairs": line([[-6, 5], [-6, 2], [-2, 2], [-2, -1], [2, -1], [2, -4], [6, -4]]); break;
      case "door": line([[-5, 0], [4, 0]]); line([[1, -3.5], [4.5, 0], [1, 3.5]]); break;
      case "ramp": line([[-6, 4], [6, 4], [6, -4], [-6, 4]]); break;
      case "zebra": for (const xx of [-5, -1.7, 1.7, 5]) line([[xx, -5], [xx, 5]]); break;
      case "bike": g.beginPath(); g.arc(-3.5 * s, 2 * s, 3 * s, 0, 7); g.stroke(); g.beginPath(); g.arc(3.5 * s, 2 * s, 3 * s, 0, 7); g.stroke(); line([[-3.5, 2], [-1, -3], [3.5, 2]]); break;
      case "tree": g.beginPath(); g.arc(0, -1.5 * s, 4.5 * s, 0, 7); g.fill(); line([[0, 2], [0, 6]]); break;
      case "roof": line([[-6, 1], [0, -5], [6, 1]]); line([[-4, 0], [-4, 5], [4, 5], [4, 0]]); break;
      case "room": line([[-4, 6], [-4, -6], [4, -6], [4, 6]]); g.beginPath(); g.arc(2 * s, 0.5 * s, 1.1 * s, 0, 7); g.fill(); break;
      case "flask": line([[-2, -6], [-2, -1], [-6, 6], [6, 6], [2, -1], [2, -6]]); break;
      case "person": g.beginPath(); g.arc(0, -3 * s, 2.8 * s, 0, 7); g.fill(); line([[-5, 6], [-5, 3.5], [5, 3.5], [5, 6]]); break;
      default: {
        const txt = kind || "";
        g.font = `800 ${Math.round((txt.length > 2 ? 8 : txt.length > 1 ? 10 : 13) * s)}px system-ui, sans-serif`;
        g.textAlign = "center"; g.textBaseline = "middle"; g.fillText(txt, 0, 0.5 * s);
      }
    }
  }
  function badge(g, x, y, kind, r, hl) {
    const ic = ICON[kind];
    if (!ic) return;
    g.save(); g.translate(x, y);
    g.fillStyle = "rgba(0,0,0,.4)"; g.beginPath(); g.arc(0, 1.5, r + 1.5, 0, 7); g.fill();
    g.fillStyle = ic[0]; g.strokeStyle = hl ? "#fde68a" : "rgba(255,255,255,.85)"; g.lineWidth = hl ? 3 : 1.5;
    g.beginPath(); g.arc(0, 0, r, 0, 7); g.fill(); g.stroke();
    glyph(g, ic[1], r);
    g.restore();
  }
  function roomTag(g, x, y, p, scale, hl) {  // a room: its number on a tag
    const num = p.label.replace(/^Room /, "");
    g.save();
    g.font = `800 ${Math.round(12 * scale)}px system-ui, sans-serif`;
    const w = g.measureText(num).width + 12 * scale, h = 19 * scale;
    g.fillStyle = ICON[p.kind][0]; g.strokeStyle = hl ? "#fde68a" : "rgba(255,255,255,.7)"; g.lineWidth = hl ? 3 : 1.2;
    g.beginPath(); g.roundRect(x - w / 2, y - h / 2, w, h, 5 * scale); g.fill(); g.stroke();
    g.fillStyle = "#fff"; g.textAlign = "center"; g.textBaseline = "middle"; g.fillText(num, x, y + 0.5);
    g.restore();
    return [w, h];
  }
  function text(g, s, x, y, size, col, weight, boxes) {  // boxes: skip the text if it would overlap one
    g.save(); g.font = `${weight || 700} ${size}px system-ui, sans-serif`; g.textAlign = "center"; g.textBaseline = "middle";
    if (boxes) {
      const w = g.measureText(s).width + 6, b = [x - w / 2, y - size * 0.7, w, size * 1.4];
      if (boxes.some((o) => b[0] < o[0] + o[2] && o[0] < b[0] + b[2] && b[1] < o[1] + o[3] && o[1] < b[1] + b[3])) { g.restore(); return false; }
      boxes.push(b);
    }
    g.lineWidth = 4; g.strokeStyle = "rgba(2,6,23,.9)"; g.lineJoin = "round"; g.strokeText(s, x, y);
    g.fillStyle = col || "#f8fafc"; g.fillText(s, x, y); g.restore();
    return true;
  }
  function polyline(g, v, pts, width, col, dash) {
    if (pts.length < 2) return;
    g.save(); g.lineWidth = width; g.strokeStyle = col; g.lineCap = g.lineJoin = "round"; g.setLineDash(dash || []);
    g.beginPath(); pts.forEach(([x, y], i) => { const [a, b] = v.pt(x, y); i ? g.lineTo(a, b) : g.moveTo(a, b); }); g.stroke(); g.restore();
  }
  function chevrons(g, v, pts, every, size) {  // small arrows along the route, the way to go
    g.save(); g.fillStyle = "#fff"; g.globalAlpha = 0.9;
    let next = every / 2;  // canvas px along the line to the next chevron
    for (let i = 0; i + 1 < pts.length; i++) {
      const [ax, ay] = v.pt(...pts[i]), [bx, by] = v.pt(...pts[i + 1]);
      const L = Math.hypot(bx - ax, by - ay), a = Math.atan2(by - ay, bx - ax);
      for (; next <= L; next += every) {
        const x = ax + ((bx - ax) * next) / L, y = ay + ((by - ay) * next) / L;
        g.save(); g.translate(x, y); g.rotate(a); g.beginPath();
        g.moveTo(size * 0.6, 0); g.lineTo(-size * 0.5, size * 0.55); g.lineTo(-size * 0.2, 0); g.lineTo(-size * 0.5, -size * 0.55); g.fill(); g.restore();
      }
      next -= L;
    }
    g.restore();
  }
  function ahead(pts, x, y) {  // the polyline from the nearest point to (x, y) on
    let best = [0, pts[0], Infinity];
    for (let i = 0; i + 1 < pts.length; i++) {
      const [ax, ay] = pts[i], [bx, by] = pts[i + 1], dx = bx - ax, dy = by - ay, l2 = dx * dx + dy * dy;
      const t = l2 < 1e-9 ? 0 : Math.max(0, Math.min(1, ((x - ax) * dx + (y - ay) * dy) / l2));
      const p = [ax + t * dx, ay + t * dy], d = Math.hypot(p[0] - x, p[1] - y);
      if (d < best[2]) best = [i, p, d];
    }
    return [best[1], ...pts.slice(best[0] + 1)];
  }
  const route = () => (st && st.route) || [];
  const nav = () => (st && st.nav) || {};
  // the chair between two states (they come 10 times a second): moved on smoothly, frame by frame
  const glide = { a: null, b: null, t: 0 };
  function chair() {
    const b = glide.b || { k: 0, x: 0, y: 0, h: 0 }, a = glide.a;
    if (!a || a.k !== b.k) return b;
    const f = Math.min(1, (performance.now() - glide.t) / 100), dh = Math.atan2(Math.sin(b.h - a.h), Math.cos(b.h - a.h));
    if (Math.hypot(b.x - a.x, b.y - a.y) > 3) return b;  // a jump (a new start): no glide
    return { k: b.k, x: a.x + (b.x - a.x) * f, y: a.y + (b.y - a.y) * f, h: a.h + dh * f };
  }
  function drawRoute(g, v, k, opts) {  // this level's legs bright (the part behind the chair dim), the others dashed
    const R = route(), n = nav(), me = chair(), w = opts.width;
    R.forEach((leg, i) => {
      if (leg.kind !== "drive") return;
      if (leg.level !== k) { if (opts.others) polyline(g, v, leg.pts, w * 0.45, C.routeDim, [w, w * 1.2]); return; }
      const done = n.leg_i > i, now = leg.level === me.k && (n.leg_i === i || n.leg_i < 0);
      const pts = now ? ahead(leg.pts, me.x, me.y) : leg.pts;
      if (opts.trail && now) polyline(g, v, leg.pts, w * 0.55, C.routeDim);
      if (done) { polyline(g, v, leg.pts, w * 0.55, C.routeDim); return; }
      const dash = leg.planned === false ? [w * 1.6, w * 1.2] : null;  // only straight between nodes
      polyline(g, v, pts, w + 4, C.casing, dash);
      polyline(g, v, pts, w, C.route, dash);
      if (opts.chev && !dash) chevrons(g, v, pts, opts.chev, w * 1.1);
    });
    R.forEach((leg) => {  // the lift or stairs on the way: a badge with where it goes
      if (leg.kind === "drive" || (leg.level !== k && leg.to_level !== k)) return;
      const [sx, sy] = leg.pts[0];  // on the lift's or stairs' own icon when the map has one there
      const at = M.places.find((p) => p.level === k && p.kind === leg.kind && Math.hypot(p.x - sx, p.y - sy) < 2.5) || { x: sx, y: sy };
      const [x, y] = v.pt(at.x, at.y);
      g.save(); g.strokeStyle = C.route; g.lineWidth = 3; g.beginPath(); g.arc(x, y, opts.badge + 5, 0, 7); g.stroke(); g.restore();
      badge(g, x, y, leg.kind, opts.badge);
      if (opts.labels && leg.level === k) text(g, `${leg.kind === "lift" ? "Lift" : "Stairs"} to ${leg.to}`, x, y - opts.badge - 16, 14, "#e9d5ff", 800, opts.boxes);
    });
  }

  // ---- the minimap
  const MM_SPAN = 28;  // m across
  function drawMini() {
    const cv = $("mm");
    if (!cv || !M || !st) return;
    const css = cv.clientWidth, px = Math.round(css * dpr);
    if (cv.width !== px) { cv.width = px; cv.height = px; }
    const g = cv.getContext("2d"), R = css / 2, me = chair(), n = nav();
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.fillStyle = "#0a0f1c"; g.fillRect(0, 0, css, css);
    const v = View(R, R, css / MM_SPAN, Math.PI / 2 - me.h, me.x, me.y);
    drawPlan(g, v, me.k, 1);
    drawRoute(g, v, me.k, { width: 5, badge: 9, chev: 34 });
    for (const p of M.places) if (p.level === me.k && ICON[p.kind] && p.kind !== "room" && p.kind !== "lab" && p.kind !== "staff") {
      const [x, y] = v.pt(p.x, p.y); if (Math.hypot(x - R, y - R) < R - 8) badge(g, x, y, p.kind, 7);
    }
    for (const [lv, x, y] of st.map_people || []) if (lv === me.k) { const [a, b] = v.pt(x, y); dot(g, a, b, 4, C.people); }
    for (const [lv, kind, x, y] of st.map_drops || []) if (lv === me.k && kind !== "person") { const [a, b] = v.pt(x, y); sq(g, a, b, 7, C.drop); }
    if (n.goal_at) {
      const [gl, gx, gy] = n.goal_at;
      let [x, y] = v.pt(gx, gy);
      const d = Math.hypot(x - R, y - R);
      if (gl !== me.k || d > R - 16) {  // off the minimap (or on another floor): on its rim
        const a = Math.atan2(y - R, x - R); x = R + (R - 16) * Math.cos(a); y = R + (R - 16) * Math.sin(a);
        pin(g, x, y + 8, 11, false, performance.now());
        if (gl !== me.k) text(g, `F${floorShort(gl)}`, x, y - 22, 12, "#fde68a", 800);
      } else pin(g, x, y, 13, false, performance.now());
    }
    chairArrow(g, R, R, -Math.PI / 2, 11, st.mana_on ? C.me : C.meOff);
    const na = v.ang(Math.PI / 2), nx = R + (R - 13) * Math.cos(na), ny = R + (R - 13) * Math.sin(na);  // north on the rim
    g.fillStyle = "#0f172a"; g.strokeStyle = "#e2e8f0"; g.lineWidth = 1.5; g.beginPath(); g.arc(nx, ny, 10, 0, 7); g.fill(); g.stroke();
    text(g, "N", nx, ny + 0.5, 12, "#f87171", 900);
    const ring = g.createRadialGradient(R, R, R * 0.78, R, R, R);  // a vignette at the edge
    ring.addColorStop(0, "rgba(10,15,28,0)"); ring.addColorStop(1, "rgba(10,15,28,.75)");
    g.fillStyle = ring; g.fillRect(0, 0, css, css);
    const fl = cap(floorName(me.k)), el = $("mm-floor");
    if (el.textContent !== fl) el.textContent = fl;
  }
  function dot(g, x, y, r, col) { g.fillStyle = col; g.strokeStyle = "#1f0a14"; g.lineWidth = 1.5; g.beginPath(); g.arc(x, y, r, 0, 7); g.fill(); g.stroke(); }
  function sq(g, x, y, s, col) { g.fillStyle = col; g.strokeStyle = "#1c0d02"; g.lineWidth = 1.5; g.fillRect(x - s / 2, y - s / 2, s, s); g.strokeRect(x - s / 2, y - s / 2, s, s); }

  // ---- the next-turn banner
  const ARROW = {
    left: '<path d="M22 27V15a4 4 0 0 0-4-4H8m5-6-6 6 6 6" />',
    right: '<path d="M10 27V15a4 4 0 0 1 4-4h10m-5-6 6 6-6 6" />',
    straight: '<path d="M16 28V5m-7 7 7-7 7 7" />',
    around: '<path d="M10 28V12a6 6 0 0 1 12 0v9m-6-5 6 6 6-6" />',
    arrive: '<path d="M16 29s-9-8.5-9-15a9 9 0 0 1 18 0c0 6.5-9 15-9 15z" /><circle cx="16" cy="14" r="3" />',
    lift: '<rect x="7" y="5" width="18" height="22" rx="2" /><path d="M12 13l4-4 4 4M12 19l4 4 4-4" />',
    stairs_up: '<path d="M4 27h6v-6h6v-6h6V9h6M20 4h8v8" />',
    stairs_down: '<path d="M4 9h6v6h6v6h6v6h6M20 28h8v-8" />',
    fail: '<path d="M9 9l14 14M23 9 9 23" />',
  };
  const svg = (k) => `<svg viewBox="0 0 32 32" fill="none" stroke="#fff" stroke-width="3" stroke-linecap="round" stroke-linejoin="round">${ARROW[k] || ARROW.straight}</svg>`;
  function fmtEta(s) { return s == null ? "" : s < 60 ? "under a minute" : s < 3600 ? `${Math.round(s / 60)} min` : `${(s / 3600).toFixed(1)} h`; }
  function fmtDist(d) { return d == null ? "" : d < 1000 ? `${Math.round(d)} m` : `${(d / 1000).toFixed(1)} km`; }
  let lastBanner = "";
  function drawBanner() {
    const n = nav(), el = $("nav-banner");
    const on = !!n.goal;
    let big = n.next || "", icon = n.turn || "straight", cls = "";
    if (n.state === "planning") { big = "Planning the route"; icon = "straight"; }
    if (n.state === "asking") { big = `${n.question || "MANA asks: go on?"} (Y / N)`; icon = "stairs_down"; }
    if (n.state === "failed") { big = `No way to ${n.goal}`; icon = "fail"; cls = "failed"; }
    if (n.state === "arrived") { big = `Arrived at ${n.goal}`; icon = "arrive"; cls = "arrived"; }
    const small = n.state === "arrived" || n.state === "failed" || n.state === "planning" ? "" :
      `${fmtDist(n.dist_m)}${n.eta_s != null ? " · " + fmtEta(n.eta_s) : ""} to ${n.goal}`;
    const html = `<div class="ico">${svg(icon)}</div><div class="txt"><div class="big">${esc(big)}</div>` +
      `<div class="small">${n.auto ? '<span class="auto">AUTO</span>' : ""}${esc(small)}</div></div>`;
    el.className = (on ? "on " : "") + cls;
    if (html !== lastBanner) { el.innerHTML = html; lastBanner = html; }
  }

  // ---- the full map
  const big = { open: false, k: 0, x: 0, y: 0, s: 20, follow: true, dirty: true, hover: null, drag: null, pointers: new Map(), pending: null, t0: 0 };
  function fitScale(k) {
    const L = M.levels[k], cv = $("bm");
    return Math.min((cv.clientWidth - INSET.l - INSET.r) / (L.w * L.res), (cv.clientHeight - INSET.t - INSET.b) / (L.h * L.res));
  }
  function open(on) {
    big.open = on === undefined ? !big.open : on;
    $("bigmap").classList.toggle("on", big.open);
    if (big.open) {
      const me = chair();
      big.k = me.k; big.follow = true; big.x = me.x; big.y = me.y;
      big.s = Math.max(fitScale(big.k), 14);
      big.dirty = true; floors(); requestAnimationFrame(frame);
    } else { $("bm-q").blur(); sugg.hide(); }
  }
  const INSET = { l: 20, r: 110, t: 96, b: 250 };  // the panels round the map: the card is below
  function fit() {  // the whole floor in sight, between the panels
    const L = M.levels[big.k], cv = $("bm"), W = cv.clientWidth, H = cv.clientHeight;
    big.follow = false; big.s = fitScale(big.k);
    const sx = (INSET.l + W - INSET.r) / 2, sy = (INSET.t + H - INSET.b) / 2;
    big.x = L.origin[0] + (L.w * L.res) / 2 + (W / 2 - sx) / big.s;
    big.y = L.origin[1] + (L.h * L.res) / 2 - (H / 2 - sy) / big.s;
    big.dirty = true;
  }
  function bigView() {
    const cv = $("bm");
    return View(cv.clientWidth / 2, cv.clientHeight / 2, big.s, 0, big.x, big.y);
  }
  function setLevel(k, keepFollow) {
    if (!(k in M.levels)) return;
    big.k = +k; big.follow = !!keepFollow && big.k === chair().k;
    const L = M.levels[k], x0 = L.origin[0], y0 = L.origin[1], x1 = x0 + L.w * L.res, y1 = y0 + L.h * L.res;
    if (big.x < x0 || big.x > x1 || big.y < y0 || big.y > y1) fit();  // the whole floor
    else if (big.follow) { const me = chair(); big.x = me.x; big.y = me.y; }
    big.dirty = true; floors();
  }
  let lastLevel = null;
  function floors() {
    const R = route(), n = nav(), me = chair(), el = $("bm-floors");
    const used = new Set(R.flatMap((l) => [l.level, l.to_level]));
    const ks = Object.keys(M.levels).map(Number).sort((a, b) => b - a);
    const html = '<div class="hd">FLOOR</div>' + ks.map((k) => `<button data-k="${k}" class="${k === big.k ? "view" : ""}" title="${esc(cap(floorName(k)))} (PgUp / PgDn)">` +
      `${esc(floorShort(k))}${k === me.k ? '<i class="me"></i>' : ""}${n.goal_at && n.goal_at[0] === k ? '<i class="goal"></i>' : used.has(k) ? '<i class="rt"></i>' : ""}</button>`).join("");
    if (el.innerHTML !== html) el.innerHTML = html;
    $("bm-title").innerHTML = `${esc(cap(floorName(big.k)))}<small>${big.k === me.k ? "You are on this floor" : `You are on ${esc(floorName(me.k))}`}</small>`;
  }
  function placeAt(px, py) {  // the place under the pointer (canvas px), or null
    const v = bigView();
    let best = null, bd = 18;
    for (const p of M.places) {
      if (p.level !== big.k || !ICON[p.kind]) continue;
      const [x, y] = v.pt(p.x, p.y), d = Math.hypot(x - px, y - py);
      if (d < bd) { best = p; bd = d; }
    }
    return best;
  }
  function frame(t) {
    if (!big.open) return;
    if (!st) { requestAnimationFrame(frame); return; }
    if (big.follow) { const me = chair(); if (me.k === big.k && (Math.abs(me.x - big.x) > 1e-3 || Math.abs(me.y - big.y) > 1e-3)) { big.x = me.x; big.y = me.y; big.dirty = true; } }
    drawBig(t);
    requestAnimationFrame(frame);
  }
  function drawBig(t) {
    const cv = $("bm"), W = cv.clientWidth, H = cv.clientHeight;
    if (cv.width !== Math.round(W * dpr) || cv.height !== Math.round(H * dpr)) { cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr); }
    const g = cv.getContext("2d"), v = bigView(), me = chair(), n = nav(), k = big.k;
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.fillStyle = "#070b15"; g.fillRect(0, 0, W, H);
    grid(g, v, W, H);
    if (k > 0 && k !== 5) drawPlan(g, v, 0, 0.12);  // the ground floor under an upper one, faint
    drawPlan(g, v, k, 1);
    const boxes = [], named = [];  // labels drawn so far: one that would overlap is left out
    drawRoute(g, v, k, { width: Math.max(5, Math.min(9, big.s * 0.28)), badge: 13, others: true, trail: true, labels: true, chev: 46, boxes });
    // places: rooms as number tags, the rest as badges; labels once there is room for them
    const sc = Math.max(0.85, Math.min(1.25, big.s / 26)), labels = big.s > 9;
    const shown = M.places.filter((p) => {
      if (p.level !== k || !ICON[p.kind]) return false;
      const [x, y] = v.pt(p.x, p.y);
      return x > -40 && y > -40 && x < W + 40 && y < H + 40;
    }).sort((a, b) => (b === big.hover) - (a === big.hover));
    for (const p of shown) {
      const [x, y] = v.pt(p.x, p.y), hl = big.hover === p;
      if (p.kind === "room" || p.kind === "lab" || p.kind === "staff") {
        const [w, h] = roomTag(g, x, y, p, sc, hl);
        boxes.push([x - w / 2, y - h / 2, w, h]);
        if (big.s > 22 && p.kind !== "room") text(g, p.kind === "lab" ? "Lab" : "Staff room", x, y + 17 * sc, 12, "#cbd5e1", 600, boxes);
      } else {
        badge(g, x, y, p.kind, 11 * sc, hl);
        boxes.push([x - 11 * sc, y - 11 * sc, 22 * sc, 22 * sc]);
        const name = p.kind === "toilets" && !hl ? "Toilets" : p.label;  // the pair: one "Toilets"
        const twin = named.some((o) => o[0] === name && Math.hypot(o[1] - x, o[2] - y) < 140);
        if (labels && !twin && (big.s > 18 || !["lift", "stairs", "toilets"].includes(p.kind) || hl)) {
          if (text(g, name, x, y + 22 * sc, 13, "#e2e8f0", 700, boxes)) named.push([name, x, y]);
        }
      }
    }
    for (const [lv, x, y] of st.map_people || []) if (lv === k) { const [a, b] = v.pt(x, y); dot(g, a, b, Math.max(4, big.s * 0.18), C.people); }
    for (const [lv, kind, x, y] of st.map_drops || []) if (lv === k && kind !== "person") { const [a, b] = v.pt(x, y); sq(g, a, b, Math.max(7, big.s * 0.3), C.drop); }
    if (n.goal_at) {
      const [gl, gx, gy] = n.goal_at, [x, y] = v.pt(gx, gy);
      pin(g, x, y, 16, gl !== k, t);
      if (gl !== k) text(g, `${n.goal} (${floorName(gl)})`, x, y - 50, 14, "#fde68a", 800);
    } else if (big.pending && big.pending.at && big.pending.at[0] === k) {
      const [x, y] = v.pt(big.pending.at[1], big.pending.at[2]); pin(g, x, y, 16, true, t);
    }
    const [cx, cy] = v.pt(me.x, me.y);
    chairArrow(g, cx, cy, v.ang(me.h), 12, st.mana_on ? C.me : C.meOff, me.k !== k);
    if (me.k !== k) text(g, `You (${floorName(me.k)})`, cx, cy - 26, 13, "#bbf7d0", 800);
    if (big.hover) {  // the hovered place's card at the pointer
      const p = big.hover, [x, y] = v.pt(p.x, p.y);
      tip(g, x + 18, y - 18, p.label, p.sub, "Click: set as destination");
    }
    scaleBar(g, W, H);
    big.dirty = false;
  }
  function tip(g, x, y, a, b, c) {
    g.save(); g.font = "800 16px system-ui, sans-serif";
    const w = Math.max(g.measureText(a).width, 170) + 24; g.font = "600 13px system-ui, sans-serif";
    const w2 = Math.max(w, g.measureText(b).width + 24, g.measureText(c).width + 24), h = 70;
    const cv = $("bm"); if (x + w2 > cv.clientWidth - 90) x -= w2 + 36; if (y - h < 70) y += h;
    g.fillStyle = "rgba(15,23,42,.95)"; g.strokeStyle = "rgba(250,204,21,.7)"; g.lineWidth = 1.5;
    g.beginPath(); g.roundRect(x, y - h, w2, h, 10); g.fill(); g.stroke();
    g.fillStyle = "#f8fafc"; g.font = "800 16px system-ui, sans-serif"; g.textBaseline = "top"; g.fillText(a, x + 12, y - h + 9);
    g.fillStyle = "#cbd5e1"; g.font = "600 13px system-ui, sans-serif"; g.fillText(b, x + 12, y - h + 31);
    g.fillStyle = "#fde68a"; g.fillText(c, x + 12, y - h + 49); g.restore();
  }
  function grid(g, v, W, H) {  // a faint 10 m grid under the plans
    const step = big.s > 6 ? 10 : 50;
    const [x0, y1] = v.world(0, 0), [x1, y0] = v.world(W, H);
    g.save(); g.strokeStyle = "rgba(148,163,184,.06)"; g.lineWidth = 1; g.beginPath();
    for (let x = Math.ceil(x0 / step) * step; x < x1; x += step) { const [a] = v.pt(x, 0); g.moveTo(a, 0); g.lineTo(a, H); }
    for (let y = Math.ceil(y0 / step) * step; y < y1; y += step) { const [, b] = v.pt(0, y); g.moveTo(0, b); g.lineTo(W, b); }
    g.stroke(); g.restore();
  }
  function scaleBar(g, W, H) {
    const m = [1, 2, 5, 10, 20, 50, 100].find((d) => d * big.s > 70) || 100, w = m * big.s, x = W - 24 - w, y = H - 82;
    g.save(); g.strokeStyle = "#e2e8f0"; g.lineWidth = 2; g.beginPath(); g.moveTo(x, y - 6); g.lineTo(x, y); g.lineTo(x + w, y); g.lineTo(x + w, y - 6); g.stroke();
    g.restore(); text(g, `${m} m`, x + w / 2, y - 12, 13, "#e2e8f0", 700);
  }

  // ---- the destination card
  function stepWords(leg, i, R) {
    if (leg.kind === "drive") return `Drive ${fmtDist(leg.dist_m)} to ${leg.to}${leg.planned === false ? " (no planned path: drive it yourself)" : ""}`;
    if (leg.kind === "lift") return `Lift to ${leg.to}`;
    if (leg.to_level > leg.level) return `Stairs up to ${leg.to} (MANA climbs backwards)`;
    const first = !R.slice(0, i).some((l) => l.kind === "stairs" && l.to_level < l.level);  // asked once a trip
    return `Stairs down to ${leg.to}${first ? " (MANA asks you first)" : ""}`;
  }
  let lastCard = "";
  function drawCard() {
    const p = big.pending, n = p ? { goal: p.label, state: "planning" } : nav(), R = p ? [] : route(), el = $("bm-card");
    if (!n.goal) { el.classList.remove("on"); lastCard = ""; return; }
    const place = M.places.find((q) => (p ? q.label === p.label && p.at && q.level === p.at[0] : q.name === n.goal_name));
    const name = n.goal, at = p ? p.at : n.goal_at;
    const sub = place ? place.sub : at ? floorName(at[0]) : "";
    const state = n.state;
    const chip = { planning: ["plan", "Planning"], driving: n.auto ? ["go", "MANA driving"] : ["", "Follow the route"], lift: ["", "At the lift"],
      stairs: ["", "Stairs"], asking: ["plan", "MANA asks"], arrived: ["done", "Arrived"], failed: ["bad", "No route"], idle: ["", ""] }[state] || ["", state];
    const via = [...new Set(R.filter((l) => l.kind !== "drive").map((l) => l.kind))];
    const facts = state === "planning" ? "Finding the way..." : state === "failed" ? "MANA found no way there from here" :
      state === "arrived" ? "You are there" :
      `${fmtDist(n.dist_m)} <span>·</span> ${fmtEta(n.eta_s)}${via.length ? ` <span>· via the ${via.join(" and ")}</span>` : ""}`;
    const steps = R.length && !["arrived", "failed"].includes(state) ? `<ol>${R.map((l, i) => `<li class="${i === n.leg_i ? "now" : ""}">${esc(stepWords(l, i, R))}</li>`).join("")}</ol>` : "";
    // another floor: the lift (the quickest) or the stairs (SAHARA climbs them), the user's pick
    const other = at && chair().k !== at[0] && ["driving", "lift", "stairs", "failed", "planning"].includes(state) &&
      (!R.length || R[0].level === chair().k);  // still on the floor the trip starts from
    const pick = n.via || (via.length === 1 ? via[0] : "");
    const viaRow = other && !p ? `<div class="via">Via <button data-a="via-lift" class="${pick === "lift" ? "on" : ""}">Lift</button>` +
      `<button data-a="via-stairs" class="${pick === "stairs" ? "on" : ""}">Stairs (SAHARA climbs)</button></div>` : "";
    const ask = state === "asking" ? `<div class="ask">${esc(n.question || "MANA asks: go on?")}</div>` : "";
    const go = state === "asking" ? '<button class="go" data-a="yes">Yes (Y)</button><button class="stop" data-a="no">No (N)</button>'
      : ["driving", "lift", "stairs"].includes(state)
        ? (n.auto ? '<button class="stop" data-a="stop">Stop autopilot</button>' : '<button class="go" data-a="go">Go: MANA drives (Enter)</button>') : "";
    const html = `<div class="row1"><div><div class="name">${esc(cap(name))}</div><div class="sub">${esc(sub)}</div></div>` +
      `${chip[1] ? `<div class="chip ${chip[0]}">${esc(chip[1])}</div>` : ""}</div><div class="facts">${facts}</div>${steps}${viaRow}${ask}` +
      `<div class="btns">${go}<button class="cancel" data-a="cancel">Cancel</button></div>`;
    el.classList.add("on");
    if (html !== lastCard) { el.innerHTML = html; lastCard = html; }
  }
  function goto(target, auto) {
    const g = { ...target }; if (auto) g.auto = true;
    send({ t: "goto", goto: g });
  }
  function choosePlace(p, auto) {
    big.pending = { label: p.label, at: [p.level, p.x, p.y], t: Date.now(), prev: nav().goal };
    goto({ place: p.name }, auto);
    if (!big.open) return;
    if (p.level !== big.k) { setLevel(p.level); fit(); return; }  // another floor: the whole of it
    const v = bigView(), [x, y] = v.pt(p.x, p.y), cv = $("bm");  // this floor: in sight
    if (x < 80 || y < 80 || x > cv.clientWidth - 120 || y > cv.clientHeight - 260) { big.follow = false; big.x = p.x; big.y = p.y; }
  }
  function toast(s) { const el = $("bm-toast"); el.textContent = s; el.classList.add("on"); clearTimeout(el.t); el.t = setTimeout(() => el.classList.remove("on"), 2500); }

  // ---- search with suggestions (the full map's box and the HUD's "go to" box)
  function matches(q) {
    const words = q.toLowerCase().replace(/'s/g, "").split(/\s+/).filter(Boolean), me = chair();
    if (!words.length) return [];
    return M.places.filter((p) => {
      const hay = `${p.label} ${p.sub} ${p.name.replace(/_/g, " ")} f${floorShort(p.level)}`.toLowerCase().replace(/'s/g, "");
      return words.every((w) => hay.includes(w));
    }).map((p) => [p, (p.label.toLowerCase().startsWith(words[0]) ? 0 : 1) * 10 + Math.abs(p.level - me.k)])
      .sort((a, b) => a[1] - b[1] || a[0].level - b[0].level || a[0].label.localeCompare(b[0].label, undefined, { numeric: true })).slice(0, 8).map((a) => a[0]);
  }
  function suggest(input, list, onPick) {
    let items = [], sel = -1;
    const show = () => {
      items = matches(input.value); sel = items.length ? 0 : -1;
      list.innerHTML = items.map((p, i) => `<div data-i="${i}" class="${i === sel ? "sel" : ""}"><canvas width="52" height="52"></canvas><b>${esc(p.label)}</b><span>${esc(p.sub)}</span></div>`).join("");
      list.querySelectorAll("canvas").forEach((c, i) => {
        const g = c.getContext("2d"), p = items[i]; g.scale(2, 2);
        badge(g, 13, 13, p.kind, 11);
      });
      list.classList.toggle("on", items.length > 0 && document.activeElement === input);
    };
    const mark = () => list.querySelectorAll("div").forEach((d, i) => d.classList.toggle("sel", i === sel));
    input.addEventListener("input", show);
    input.addEventListener("focus", show);
    input.addEventListener("blur", () => setTimeout(() => list.classList.remove("on"), 150));
    input.addEventListener("keydown", (e) => {
      if (e.code === "ArrowDown" || e.code === "ArrowUp") { if (items.length) { sel = (sel + (e.code === "ArrowDown" ? 1 : items.length - 1)) % items.length; mark(); } e.preventDefault(); }
      else if (e.code === "Enter" || e.code === "NumpadEnter") { onPick(items[sel] || null, input.value); input.value = ""; list.classList.remove("on"); input.blur(); e.preventDefault(); }
      else if (e.code === "Escape") { input.blur(); e.preventDefault(); }
      e.stopPropagation();
    });
    list.addEventListener("mousedown", (e) => { const d = e.target.closest("[data-i]"); if (d) { e.preventDefault(); onPick(items[+d.dataset.i], input.value); input.value = ""; list.classList.remove("on"); input.blur(); } });
    return { hide: () => list.classList.remove("on") };
  }
  let sugg = { hide() {} };

  // ---- input on the full map
  function wire() {
    const cv = $("bm");
    const local = (e) => { const r = cv.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
    const zoomAt = (px, py, f) => {
      const v = bigView(), [wx, wy] = v.world(px, py);
      big.s = Math.max(2, Math.min(120, big.s * f));
      big.x = wx - (px - v.cx) / big.s; big.y = wy + (py - v.cy) / big.s; big.follow = false; big.dirty = true;
    };
    cv.addEventListener("wheel", (e) => { const [x, y] = local(e); zoomAt(x, y, e.deltaY < 0 ? 1.18 : 1 / 1.18); e.preventDefault(); }, { passive: false });
    cv.addEventListener("pointerdown", (e) => {
      cv.setPointerCapture(e.pointerId); big.pointers.set(e.pointerId, local(e));
      if (big.pointers.size === 1) big.drag = { at: local(e), moved: 0, t: Date.now() };
    });
    cv.addEventListener("pointermove", (e) => {
      const p = local(e); big.mouse = p;
      if (big.pointers.has(e.pointerId)) {
        const prev = big.pointers.get(e.pointerId);
        if (big.pointers.size === 2) {  // pinch
          const [a, b] = [...big.pointers.values()], d0 = Math.hypot(a[0] - b[0], a[1] - b[1]);
          big.pointers.set(e.pointerId, p);
          const [c, d] = [...big.pointers.values()], d1 = Math.hypot(c[0] - d[0], c[1] - d[1]);
          if (d0 > 0) zoomAt((c[0] + d[0]) / 2, (c[1] + d[1]) / 2, d1 / d0);
          if (big.drag) big.drag.moved = 99;
          return;
        }
        big.pointers.set(e.pointerId, p);
        if (big.drag) {
          big.drag.moved += Math.hypot(p[0] - prev[0], p[1] - prev[1]);
          if (big.drag.moved > 5) { big.x -= (p[0] - prev[0]) / big.s; big.y += (p[1] - prev[1]) / big.s; big.follow = false; cv.classList.add("drag"); }
        }
      } else {
        const h = placeAt(p[0], p[1]);
        if (h !== big.hover) { big.hover = h; cv.classList.toggle("over", !!h); }
      }
      big.dirty = true;
    });
    const up = (e) => {
      const was = big.pointers.has(e.pointerId); big.pointers.delete(e.pointerId);
      cv.classList.remove("drag");
      if (!was || !big.drag) return;
      const d = big.drag; big.drag = big.pointers.size ? big.drag : null;
      if (e.type !== "pointerup" || d.moved > 5 || Date.now() - d.t > 700) return;
      const [px, py] = local(e), p = placeAt(px, py);
      if (p) { choosePlace(p, false); return; }
      const [wx, wy] = bigView().world(px, py), ok = freeAt(big.k, wx, wy);
      if (ok === false) { toast("The chair cannot go there: pick a floor, a room or a place"); return; }
      big.pending = { label: `the point on ${floorName(big.k)}`, at: [big.k, wx, wy], t: Date.now(), prev: nav().goal };
      goto({ level: big.k, x: +wx.toFixed(2), y: +wy.toFixed(2) }, false);
    };
    cv.addEventListener("pointerup", up); cv.addEventListener("pointercancel", up);
    cv.addEventListener("pointerleave", () => { big.mouse = null; big.hover = null; });
    $("bm-floors").addEventListener("click", (e) => { const b = e.target.closest("[data-k]"); if (b) setLevel(+b.dataset.k, true); });
    $("bm-close").onclick = () => open(false);
    $("bm-tools").addEventListener("click", (e) => {
      const a = e.target.closest("[data-a]"); if (!a) return;
      const cvw = cv.clientWidth / 2, cvh = cv.clientHeight / 2;
      if (a.dataset.a === "in") zoomAt(cvw, cvh, 1.4);
      if (a.dataset.a === "out") zoomAt(cvw, cvh, 1 / 1.4);
      if (a.dataset.a === "me") { const me = chair(); setLevel(me.k, true); big.follow = true; big.x = me.x; big.y = me.y; }
      if (a.dataset.a === "fit") fit();
    });
    $("bm-card").addEventListener("click", (e) => {
      const a = e.target.closest("[data-a]"); if (!a) return;
      if (a.dataset.a === "go") send({ t: "auto", auto: true });
      if (a.dataset.a === "stop") send({ t: "auto", auto: false });
      if (a.dataset.a === "cancel") { big.pending = null; send({ t: "goto", goto: "cancel" }); }
      if (a.dataset.a === "yes" || a.dataset.a === "no") send({ t: "answer", answer: a.dataset.a });
      if (a.dataset.a.startsWith("via-")) {  // the same destination, by the lift or the stairs
        const n = nav(), via = a.dataset.a.slice(4);
        const target = n.goal_name ? { place: n.goal_name } : n.goal_at ? { level: n.goal_at[0], x: n.goal_at[1], y: n.goal_at[2] } : null;
        if (target && n.via !== via) send({ t: "goto", goto: { ...target, via, ...(n.auto ? { auto: true } : {}) } });
      }
      a.blur();
    });
    $("mm-wrap").onclick = () => open(true);
    $("mm-btn").onclick = (e) => { e.stopPropagation(); open(true); };
    sugg = suggest($("bm-q"), $("bm-sugg"), (p, text) => {
      if (p) choosePlace(p, false);
      else if (text.trim()) { big.pending = { label: text.trim(), t: Date.now(), prev: nav().goal }; goto({ place: text.trim() }, false); }
    });
    const hud = $("dest");  // the HUD's box: Enter drives there at once, as before
    if (hud) {
      const wrap = document.createElement("div"); wrap.className = "srch"; hud.parentNode.insertBefore(wrap, hud); wrap.appendChild(hud);
      const list = document.createElement("div"); list.className = "sugg"; wrap.appendChild(list);
      suggest(hud, list, (p, text) => { if (p) choosePlace(p, true); else if (text.trim()) goto({ place: text.trim() }, true); });
    }
    document.addEventListener("keydown", (e) => {
      if (e.target.tagName === "INPUT") return;
      if ((e.code === "Tab" || e.code === "KeyG") && !e.repeat && !e.ctrlKey && !e.altKey && !e.metaKey) { open(); e.preventDefault(); e.stopImmediatePropagation(); return; }
      if ((e.code === "KeyY" || e.code === "KeyN") && nav().state === "asking") { send({ t: "answer", answer: e.code === "KeyY" ? "yes" : "no" }); e.preventDefault(); return; }
      if (!big.open) return;
      const stop = () => { e.preventDefault(); e.stopImmediatePropagation(); };
      const ks = Object.keys(M.levels).map(Number).sort((a, b) => a - b);
      if (e.code === "Escape") { open(false); stop(); }
      else if (e.code === "PageUp" || e.code === "PageDown") { const i = ks.indexOf(big.k) + (e.code === "PageUp" ? 1 : -1); if (i >= 0 && i < ks.length) setLevel(ks[i], true); stop(); }
      else if (e.code === "Equal" || e.code === "NumpadAdd") { zoomAt(cv.clientWidth / 2, cv.clientHeight / 2, 1.4); stop(); }
      else if (e.code === "Minus" || e.code === "NumpadSubtract") { zoomAt(cv.clientWidth / 2, cv.clientHeight / 2, 1 / 1.4); stop(); }
      else if (e.code === "Slash") { $("bm-q").focus(); stop(); }
      else if (e.code === "Enter" && nav().goal && !nav().auto) { send({ t: "auto", auto: true }); stop(); }
      else if (e.code === "Enter") { $("bm-q").focus(); stop(); }
    }, true);
    window.addEventListener("resize", () => { big.dirty = true; drawMini(); });
  }
  function legend() {
    const items = [["me", "You (green: MANA on)"], ["pin", "Destination"], ["route", "Your route"], ["people", "People"],
      ["drop", "Things dropped"], ["lift", "Lift"], ["stairs", "Stairs"], ["toilets", "Toilets"]];
    $("bm-legend").innerHTML = items.map(([k, s]) => `<div><canvas width="44" height="44" data-l="${k}"></canvas>${esc(s)}</div>`).join("");
    $("bm-legend").querySelectorAll("canvas").forEach((c) => {
      const g = c.getContext("2d"), k = c.dataset.l; g.scale(2, 2);
      if (k === "me") chairArrow(g, 11, 11, -Math.PI / 2, 7, C.me);
      else if (k === "pin") pin(g, 11, 19, 9, true);
      else if (k === "route") { g.strokeStyle = C.casing; g.lineWidth = 8; g.lineCap = "round"; g.beginPath(); g.moveTo(3, 11); g.lineTo(19, 11); g.stroke(); g.strokeStyle = C.route; g.lineWidth = 5; g.stroke(); }
      else if (k === "people") dot(g, 11, 11, 5, C.people);
      else if (k === "drop") sq(g, 11, 11, 9, C.drop);
      else badge(g, 11, 11, k, 9);
    });
  }
  function build() {
    const add = (html) => document.body.insertAdjacentHTML("beforeend", html);
    add(`<div id="nav-banner"></div><div id="mm-wrap" title="The map (Tab or G)"><canvas id="mm"></canvas></div>
      <button id="mm-btn" title="Tab or G">Map (G)</button><div id="mm-floor"></div>
      <div id="bigmap"><canvas id="bm"></canvas>
        <div id="bm-top" class="bm-panel"><div id="bm-title"></div>
          <div class="srch"><input id="bm-q" placeholder="Search: room 305, toilets, lift, lobby..." autocomplete="off"><div id="bm-sugg" class="sugg"></div></div></div>
        <div id="bm-keys" class="bm-panel">Click a place or the floor to go there · drag to move · wheel to zoom · PgUp/PgDn: floors · Esc: close</div>
        <button id="bm-close" class="bm-panel">Close (Esc)</button>
        <div id="bm-floors" class="bm-panel"></div>
        <div id="bm-tools" class="bm-panel"><button data-a="me" title="Back to you">You</button><button data-a="fit" title="The whole floor">Floor</button>
          <button data-a="out" title="Zoom out (-)">&minus;</button><button data-a="in" title="Zoom in (+)">+</button></div>
        <div id="bm-legend" class="bm-panel"></div>
        <div id="bm-card" class="bm-panel"></div>
        <div id="bm-toast" class="bm-panel"></div></div>`);
  }

  return {
    init(maps, sendFn) {
      M = maps; send = sendFn; dpr = window.devicePixelRatio || 1;
      M.levels = Object.fromEntries(Object.entries(M.levels).map(([k, v]) => [Number(k), v]));
      M.places = M.places || [];
      build(); wire(); legend();
      for (const k of Object.keys(M.levels)) levelArt(Number(k));
      const loop = () => { drawMini(); requestAnimationFrame(loop); };  // the minimap glides
      requestAnimationFrame(loop);
    },
    update(m) {
      st = m;
      if (!M) return;
      const pose = m.pose || [0, 0, 0, 0];
      glide.a = glide.b ? chair() : null; glide.b = { k: m.level, x: pose[0], y: pose[1], h: pose[3] }; glide.t = performance.now();
      if (lastLevel !== null && m.level !== lastLevel && big.open) setLevel(m.level, true);  // the floor follows the chair
      lastLevel = m.level;
      const p = big.pending, n = m.nav || {}, age = p ? Date.now() - p.t : 0;
      if (p && ((n.goal && n.goal !== p.prev) || (n.goal === p.label && n.state !== "planning" && age > 600) || age > 6000)) big.pending = null;
      drawBanner();
      if (big.open) { floors(); drawCard(); }
    },
    open, isOpen: () => big.open,
    screenOf: (x, y) => bigView().pt(x, y),  // where a world point is on the full map (tests)
  };
})();
