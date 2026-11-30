const width = 640;
const height = 360;
const launch = {x: 80, y: 180};
const quay = {x: 535, y: 180, name: 'Low Bell', radius: 42};
const westBerth = {x: launch.x, y: launch.y, name: 'West berth', radius: 42};
const buoys = {
  west: {x: 280, y: 180, name: 'West buoy', radius: 36},
  cut: {x: 260, y: 100, name: 'Cut buoy', radius: 36}
};
const dockingSpeed = 28;
const topSpeed = 100;
const clamp = (value, min, max) => Math.min(max, Math.max(min, value));
const distance = (a, b) => Math.hypot(b.x - a.x, b.y - a.y);
const bearing = (a, b) => Math.atan2(b.y - a.y, b.x - a.x);

export function launchCrossing(route, saved) {
  const buoy = buoys[route];
  const initial = {...launch, angle: buoy ? bearing(launch, buoy) : 0, vx: 0, vy: 0, cleared: !buoy};
  if (!saved || !['x', 'y', 'angle', 'vx', 'vy'].every(key => Number.isFinite(saved[key]))) return initial;
  return {
    x: clamp(saved.x, 18, width - 18),
    y: clamp(saved.y, 18, height - 18),
    angle: saved.angle % (2 * Math.PI),
    vx: clamp(saved.vx, -topSpeed, topSpeed),
    vy: clamp(saved.vy, -topSpeed, topSpeed),
    cleared: !buoy || saved.cleared === true
  };
}

export function advanceCrossing(ship, route, input, seconds) {
  const turn = Number(input.has('right')) - Number(input.has('left'));
  ship.angle += turn * 2.6 * seconds;
  if (input.has('thrust') && !input.has('brake')) {
    ship.vx += Math.cos(ship.angle) * 103 * seconds;
    ship.vy += Math.sin(ship.angle) * 103 * seconds;
  }
  const drag = Math.exp(-(input.has('brake') ? 5 : 0.46) * seconds);
  const scale = Math.min(drag, topSpeed / Math.hypot(ship.vx, ship.vy));
  ship.vx *= scale;
  ship.vy *= scale;
  if (Math.hypot(ship.vx, ship.vy) < 0.6) ship.vx = ship.vy = 0;

  const x = ship.x + ship.vx * seconds;
  const y = ship.y + ship.vy * seconds;
  ship.x = clamp(x, 18, width - 18);
  ship.y = clamp(y, 18, height - 18);
  if (x !== ship.x) ship.vx = 0;
  if (y !== ship.y) ship.vy = 0;
  const buoy = buoys[route];
  if (buoy && distance(ship, buoy) <= buoy.radius) ship.cleared = true;
}

export function instruments(ship, route) {
  const target = route === 'home' ? westBerth : ship.cleared ? quay : buoys[route];
  const range = distance(ship, target);
  const speed = Math.hypot(ship.vx, ship.vy);
  const error = bearing(ship, target) - ship.angle;
  const turn = Math.atan2(Math.sin(error), Math.cos(error));
  const inside = range <= target.radius;
  return {
    target: target.name,
    targetX: target.x / width,
    targetY: target.y / height,
    speed: Math.round(speed),
    range: Math.round(range),
    course: inside ? 'In approach zone' : turn < -0.15 ? 'Turn port' : turn > 0.15 ? 'Turn starboard' : 'Hold heading',
    canDock: ship.cleared && inside && speed <= dockingSpeed,
    approaching: ship.cleared && inside
  };
}

function paintSector(context, route) {
  context.fillStyle = '#020406';
  context.fillRect(0, 0, width, height);
  context.fillStyle = '#6f7c80';
  for (let index = 0; index < 74; index++) {
    const x = (index * 257 + 19) % width;
    const y = (index * index * 29 + index * 31 + 17) % height;
    context.globalAlpha = 0.27 + (index % 5) * 0.15;
    context.fillRect(x, y, index % 9 === 0 ? 2 : 1, 1);
  }
  context.globalAlpha = 1;
  for (const [x, y, size] of [[112, 272, 13], [324, 72, 12], [353, 66, 6], [376, 50, 8], [353, 271, 10], [388, 288, 6], [579, 95, 14]]) {
    context.save();
    context.translate(x, y);
    context.scale(size, size);
    context.fillStyle = '#36353a';
    context.beginPath();
    context.moveTo(-0.9, 0.1);
    context.lineTo(-0.4, -0.47);
    context.lineTo(0.24, -0.6);
    context.lineTo(0.84, -0.32);
    context.lineTo(0.96, 0.21);
    context.lineTo(0.33, 0.49);
    context.lineTo(-0.45, 0.54);
    context.closePath();
    context.fill();
    context.fillStyle = '#696462';
    context.beginPath();
    context.moveTo(-0.9, 0.1);
    context.lineTo(-0.4, -0.47);
    context.lineTo(0.24, -0.6);
    context.lineTo(0.62, -0.3);
    context.lineTo(-0.15, 0);
    context.closePath();
    context.fill();
    context.restore();
  }
  const buoy = buoys[route];
  if (buoy) {
    context.strokeStyle = '#253632';
    context.setLineDash([3, 7]);
    context.beginPath();
    context.moveTo(launch.x, launch.y);
    context.lineTo(buoy.x, buoy.y);
    context.lineTo(quay.x, quay.y);
    context.stroke();
    context.setLineDash([]);
  }
}

function flightPainter(canvas, route) {
  const context = canvas.getContext('2d');
  const sector = document.createElement('canvas');
  sector.width = canvas.width = width;
  sector.height = canvas.height = height;
  paintSector(sector.getContext('2d'), route);

  function marker(point, active, color) {
    context.strokeStyle = active ? color : '#343d3b';
    context.beginPath();
    context.arc(point.x, point.y, point.radius, 0, Math.PI * 2);
    context.stroke();
    context.fillStyle = color;
    context.fillRect(point.x - 3, point.y - 3, 6, 6);
    context.font = '17px monospace';
    context.textAlign = 'center';
    context.fillText(point.name, point.x, point.y + point.radius + 17);
  }

  const plating = context.createLinearGradient(0, -9, 0, 10);
  plating.addColorStop(0, '#a4a9ad');
  plating.addColorStop(0.45, '#696e7a');
  plating.addColorStop(1, '#303745');

  return (ship, thrust, tender) => {
    context.drawImage(sector, 0, 0);
    if (buoys[route]) marker(buoys[route], !ship.cleared, '#d4b883');
    marker(route === 'home' ? westBerth : quay, ship.cleared, '#8cbcac');

    context.save();
    context.translate(tender.x, tender.y);
    context.fillStyle = '#38314a';
    context.fillRect(-7, -5, 17, 10);
    context.fillStyle = '#887393';
    context.fillRect(-9, -2, 18, 4);
    context.fillStyle = '#dfb878';
    context.fillRect(9, -5, 3, 2);
    context.fillRect(9, 3, 3, 2);
    context.restore();

    context.save();
    context.translate(ship.x, ship.y);
    context.rotate(ship.angle);
    if (thrust) {
      context.fillStyle = '#638db0';
      context.fillRect(-25, -3, 15, 6);
      context.fillStyle = '#c9e7ee';
      context.fillRect(-19, -2, 8, 4);
    }
    context.fillStyle = plating;
    context.beginPath();
    context.moveTo(17, 0);
    context.lineTo(-5, -10);
    context.lineTo(-13, -8);
    context.lineTo(-10, 0);
    context.lineTo(-13, 8);
    context.lineTo(-5, 10);
    context.closePath();
    context.fill();
    context.fillStyle = '#d5d6cb';
    context.fillRect(-7, -5, 15, 10);
    context.fillStyle = '#444b68';
    context.fillRect(2, -4, 8, 8);
    context.fillStyle = '#a4c3ce';
    context.fillRect(6, -4, 3, 2);
    context.restore();
  };
}

export function runCrossing(canvas, route, saved, update, persist) {
  const ship = launchCrossing(route, saved);
  const paint = flightPainter(canvas, route);
  const input = new Set();
  let frame;
  let last = performance.now();
  const started = last;
  let nextSave = last + 900;
  let moved = false;

  function checkpoint() { persist({...ship}); }

  function tick(now) {
    moved ||= input.size > 0 || ship.vx !== 0 || ship.vy !== 0;
    advanceCrossing(ship, route, input, clamp((now - last) / 1000, 0, 0.05));
    last = now;
    const seconds = (now - started) / 1000;
    const tender = {x: width - (175 + 38 * seconds) % width, y: 113 + 26 * Math.sin(seconds / 3)};
    paint(ship, input.has('thrust') && !input.has('brake'), tender);
    update(instruments(ship, route), ship.x / width, ship.y / height, {x: tender.x / width, y: tender.y / height});
    if (now >= nextSave) {
      if (moved) checkpoint();
      moved = false;
      nextSave = now + 900;
    }
    frame = requestAnimationFrame(tick);
  }

  tick(last);
  window.addEventListener('pagehide', checkpoint);
  window.addEventListener('blur', clearInput);

  function clearInput() { input.clear(); }

  return {
    control(name, active) {
      if (active) input.add(name);
      else input.delete(name);
    },
    stop() {
      cancelAnimationFrame(frame);
      window.removeEventListener('pagehide', checkpoint);
      window.removeEventListener('blur', clearInput);
    }
  };
}
