import { useEffect, useRef, useState, type PointerEvent } from "react";
import { RotateCcw } from "lucide-react";
import { useMotionLevel } from "../../lib/motion";
import { visibleMatrixIndices, type MatrixValue, type MultiplicationTerm } from "../../lib/matrixMultiplication";

type MatrixName = "A" | "B" | "C";
type Point = { x: number; y: number; z: number };
type Projected = { x: number; y: number; depth: number };
type Camera = { yaw: number; pitch: number };
type Cell = { value?: MatrixValue; highlight?: "selected" | "active" };

export interface MatrixView {
  name: MatrixName;
  rows: number;
  columns: number;
  row: number;
  column: number;
  cell: (row: number, column: number) => Cell;
}

const homeCamera: Camera = { yaw: 0.13, pitch: 0.73 };
const cellSpacing = 1.06;
const transferDuration = 820;
const multiplicationPoint = 0.46;
const arrivalPoint = 0.91;
const compact = new Intl.NumberFormat("en", { notation: "compact", maximumFractionDigits: 1 });
const keyDirections: Record<string, [number, number] | undefined> = {
  ArrowLeft: [-12, 0], ArrowRight: [12, 0], ArrowUp: [0, -12], ArrowDown: [0, 12],
};

function polygon(context: CanvasRenderingContext2D, vertices: Projected[]) {
  context.beginPath();
  for (const [index, vertex] of vertices.entries()) {
    if (index === 0) context.moveTo(vertex.x, vertex.y);
    else context.lineTo(vertex.x, vertex.y);
  }
  context.closePath();
}

function corners(center: Point, halfWidth: number, halfDepth: number) {
  return [
    { x: center.x - halfWidth, y: center.y, z: center.z - halfDepth },
    { x: center.x + halfWidth, y: center.y, z: center.z - halfDepth },
    { x: center.x + halfWidth, y: center.y, z: center.z + halfDepth },
    { x: center.x - halfWidth, y: center.y, z: center.z + halfDepth },
  ];
}

function drawRoute(
  context: CanvasRenderingContext2D,
  from: Projected,
  control: Projected,
  to: Projected,
  color: string,
  complete: boolean,
  pulse?: number,
) {
  context.strokeStyle = color;
  context.globalAlpha = complete ? 0.75 : 0.30;
  context.lineWidth = complete ? 1.7 : 1.2;
  context.setLineDash(complete ? [] : [4, 5]);
  context.beginPath();
  context.moveTo(from.x, from.y);
  context.quadraticCurveTo(control.x, control.y, to.x, to.y);
  context.stroke();
  context.globalAlpha = 1;
  context.setLineDash([]);

  if (pulse === undefined) return;
  const remaining = 1 - pulse;
  const x = remaining ** 2 * from.x + 2 * remaining * pulse * control.x + pulse ** 2 * to.x;
  const y = remaining ** 2 * from.y + 2 * remaining * pulse * control.y + pulse ** 2 * to.y;
  context.fillStyle = color;
  context.beginPath();
  context.arc(x, y, 4, 0, 2 * Math.PI);
  context.fill();
}

function drawBadge(
  context: CanvasRenderingContext2D, width: number, x: number, y: number,
  label: string, color: string, background: string, stroke: string,
) {
  context.font = "600 12px monospace";
  const pillWidth = Math.max(30, context.measureText(label).width + 16);
  const left = Math.min(width - pillWidth - 4, Math.max(4, x - pillWidth / 2));
  context.fillStyle = background;
  context.strokeStyle = stroke;
  context.lineWidth = 1;
  context.beginPath();
  context.roundRect(left, y - 11, pillWidth, 22, 5);
  context.fill();
  context.stroke();
  context.fillStyle = color;
  context.textAlign = "center";
  context.textBaseline = "middle";
  context.fillText(label, left + pillWidth / 2, y);
}

function drawScene(
  context: CanvasRenderingContext2D,
  width: number,
  height: number,
  matrices: readonly MatrixView[],
  camera: Camera,
  animation: number,
  term: MultiplicationTerm | undefined,
  ready: boolean,
  style: CSSStyleDeclaration,
) {
  const wide = width >= 555;
  const anchors = wide
    ? [{ x: -4.85, z: -2.85 }, { x: 4.85, z: -2.85 }, { x: 0, z: 3.45 }]
    : [{ x: -2.60, z: -2.9 }, { x: 2.60, z: -2.9 }, { x: 0, z: 2.8 }];
  const accents = ["--fwd", "--bwd", "--ok"].map(token => style.getPropertyValue(token).trim());
  const surface = style.getPropertyValue("--surface-3").trim();
  const border = style.getPropertyValue("--border").trim();
  const text = style.getPropertyValue("--text-1").trim();
  const muted = style.getPropertyValue("--text-2").trim();
  const violet = style.getPropertyValue("--violet").trim();
  const mix = (accent: string, percent: number) => `color-mix(in srgb, ${accent} ${percent}%, ${surface})`;
  const sinYaw = Math.sin(camera.yaw), cosYaw = Math.cos(camera.yaw);
  const sinPitch = Math.sin(camera.pitch), cosPitch = Math.cos(camera.pitch);
  const project = ({ x, y, z }: Point): Projected => {
    const groundDepth = x * sinYaw + z * cosYaw;
    return { x: x * cosYaw - z * sinYaw, y: groundDepth * sinPitch - y * cosPitch, depth: groundDepth * cosPitch + y * sinPitch };
  };
  const groups = matrices.map((matrix, index) => {
    const rows = visibleMatrixIndices(matrix.rows, matrix.row);
    const columns = visibleMatrixIndices(matrix.columns, matrix.column);
    const center = { ...anchors[index], y: 0 };
    const base = corners(center, columns.length * cellSpacing / 2 + 0.17, rows.length * cellSpacing / 2 + 0.17);
    const cells = rows.flatMap((row, i) => columns.map((column, j) => ({
      ...matrix.cell(row, column), row, column, name: matrix.name, accent: accents[index],
      center: {
        x: center.x + (j - (columns.length - 1) / 2) * cellSpacing,
        y: 0.13,
        z: center.z + (i - (rows.length - 1) / 2) * cellSpacing,
      },
    })));
    const focus = cells.find(cell => cell.row === matrix.row && cell.column === matrix.column)!;
    return { matrix, base, cells, focus, center, accent: accents[index] };
  });
  const bounds = groups.flatMap(group => group.base.flatMap(vertex => [
    project(vertex), project({ ...vertex, y: 1.56 }),
  ]));
  const xMin = Math.min(...bounds.map(point => point.x)), xMax = Math.max(...bounds.map(point => point.x));
  const yMin = Math.min(...bounds.map(point => point.y)), yMax = Math.max(...bounds.map(point => point.y));
  const scale = Math.min((width - 35) / (xMax - xMin), (height - 64) / (yMax - yMin), 69);
  const screen = (world: Point) => {
    const point = project(world);
    return { x: width / 2 + (point.x - (xMin + xMax) / 2) * scale, y: height / 2 + (point.y - (yMin + yMax) / 2) * scale, depth: point.depth };
  };

  context.clearRect(0, 0, width, height);
  context.strokeStyle = border;
  context.lineWidth = 0.7;
  context.globalAlpha = 0.25;
  for (let index = -9; index <= 9; index++) {
    for (const [start, end] of [
      [{ x: index, y: 0, z: -7 }, { x: index, y: 0, z: 7 }],
      [{ x: -9, y: 0, z: index }, { x: 9, y: 0, z: index }],
    ]) {
      const a = screen(start), b = screen(end);
      context.beginPath();
      context.moveTo(a.x, a.y);
      context.lineTo(b.x, b.y);
      context.stroke();
    }
  }
  context.globalAlpha = 1;

  for (const group of groups) {
    polygon(context, group.base.map(screen));
    context.fillStyle = mix(group.accent, 11);
    context.strokeStyle = mix(group.accent, 35);
    context.fill();
    context.stroke();
  }

  const delivered = !term || animation >= arrivalPoint;
  const heightOf = (cell: Cell & { name: MatrixName }) => {
    if (cell.highlight !== "active") return 0.29;
    if (cell.name === "C") return delivered ? 0.73 : 0.35;
    return 0.61 + 0.23 * Math.sin(Math.PI * Math.min(1, animation / multiplicationPoint));
  };
  const cells = groups.flatMap(group => group.cells).sort((a, b) => project(a.center).depth - project(b.center).depth);
  for (const cell of cells) {
    const bottom = corners(cell.center, 0.46, 0.46).map(screen);
    const topCenter = { ...cell.center, y: cell.center.y + heightOf(cell) };
    const top = corners(topCenter, 0.46, 0.46).map(screen);
    const isReceiving = cell.name === "C" && cell.highlight === "active" && !delivered;
    const intensity = isReceiving ? 34 : cell.highlight === "active" ? 70 : cell.highlight === "selected" ? 31 : 9;
    const faces = [sinYaw >= 0 ? [1, 2] : [0, 3], cosYaw >= 0 ? [2, 3] : [0, 1]];
    for (const [side, [a, b]] of faces.entries()) {
      polygon(context, [top[a], top[b], bottom[b], bottom[a]]);
      context.fillStyle = mix(cell.accent, Math.round(intensity * (side === 0 ? 0.43 : 0.68)));
      context.strokeStyle = mix(cell.accent, 21);
      context.fill();
      context.stroke();
    }
    polygon(context, top);
    context.fillStyle = mix(cell.accent, intensity);
    context.strokeStyle = mix(cell.accent, cell.highlight ? 75 : 25);
    context.fill();
    context.stroke();

    const label = screen(topCenter);
    const labelWidth = Math.max(14, scale * 0.77);
    context.font = `600 ${Math.max(10, Math.min(17, scale * 0.34))}px monospace`;
    context.textAlign = "center";
    context.textBaseline = "middle";
    context.fillStyle = cell.highlight === "active" && !isReceiving ? surface : cell.value === undefined ? muted : text;
    const shown = isReceiving ? term?.previous : cell.value;
    const value = shown?.toString() ?? "·";
    const shortValue = context.measureText(value).width <= labelWidth ? value : Number(shown).toExponential(1);
    context.fillText(shortValue, label.x, label.y, labelWidth);
  }

  const hub = { x: 0, y: 1.05, z: -0.1 };
  const hubPoint = screen(hub);
  if (term || ready) {
    const merged = Boolean(term) && animation >= multiplicationPoint;
    for (const group of groups.slice(0, 2)) {
      const cell = group.focus;
      const origin = screen({ ...cell.center, y: cell.center.y + heightOf(cell) + 0.17 });
      const control = screen({ x: (cell.center.x + hub.x) / 2, y: 1.42, z: (cell.center.z + hub.z) / 2 });
      drawRoute(context, origin, control, hubPoint, group.accent, Boolean(term), term && !merged ? animation / multiplicationPoint : undefined);
    }
    const result = groups[2].focus;
    const destination = screen({ ...result.center, y: result.center.y + heightOf(result) + 0.17 });
    const outputBend = screen({ x: result.center.x / 2, y: 1.44, z: (result.center.z + hub.z) / 2 });
    drawRoute(context, hubPoint, outputBend, destination, groups[2].accent, merged,
      merged && !delivered ? (animation - multiplicationPoint) / (arrivalPoint - multiplicationPoint) : undefined);
    let label = "×";
    if (term && merged) {
      const value = term.product.toString();
      label = `乘积 ${value.length > 9 ? term.product.toExponential(2) : value}`;
    }
    drawBadge(context, width, hubPoint.x, hubPoint.y, label, violet, surface, violet);
  }

  for (const group of groups) {
    const top = Math.min(...group.base.map(vertex => screen({ ...vertex, y: 0.52 }).y));
    const { name, rows, columns } = group.matrix;
    const label = `${name}  ${compact.format(rows)} × ${compact.format(columns)}`;
    drawBadge(context, width, screen(group.center).x, Math.max(15, top - 13), label, group.accent, surface, mix(group.accent, 45));
  }
}

function rotated(camera: Camera, dx: number, dy: number): Camera {
  return { yaw: camera.yaw + dx * 0.01, pitch: Math.max(0.26, Math.min(1.17, camera.pitch + dy * 0.009)) };
}

export default function MatrixScene({ matrices, term, ready }: {
  matrices: readonly MatrixView[];
  term?: MultiplicationTerm;
  ready: boolean;
}) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const drag = useRef<{ id: number; x: number; y: number } | null>(null);
  const transfer = useRef<{ matrices: readonly MatrixView[]; started: number } | null>(null);
  const [camera, setCamera] = useState(homeCamera);
  const motion = useMotionLevel();

  useEffect(() => {
    const element = canvas.current;
    const context = element?.getContext("2d");
    if (!element || !context) return;
    const style = getComputedStyle(element);
    let frame = 0;
    if (transfer.current?.matrices !== matrices) transfer.current = { matrices, started: performance.now() };
    const { started } = transfer.current;
    const draw = (time: number) => {
      const width = element.clientWidth, height = element.clientHeight;
      if (width < 45 || height < 65) return;
      const density = Math.min(2, window.devicePixelRatio || 1);
      const pixelWidth = Math.round(width * density), pixelHeight = Math.round(height * density);
      if (element.width !== pixelWidth || element.height !== pixelHeight) {
        element.width = pixelWidth;
        element.height = pixelHeight;
      }
      context.setTransform(density, 0, 0, density, 0, 0);
      const progress = motion === "full" && term ? Math.max(0, Math.min(1, (time - started) / transferDuration)) : 1;
      drawScene(context, width, height, matrices, camera, progress, term, ready, style);
      if (progress < 1) frame = requestAnimationFrame(draw);
    };
    function repaint() {
      cancelAnimationFrame(frame);
      draw(performance.now());
    }
    const observer = new ResizeObserver(repaint);
    observer.observe(element);
    repaint();
    return () => { observer.disconnect(); cancelAnimationFrame(frame); };
  }, [matrices, camera, term, ready, motion]);

  function beginDrag(event: PointerEvent<HTMLCanvasElement>) {
    if (event.button !== 0 || drag.current) return;
    drag.current = { id: event.pointerId, x: event.clientX, y: event.clientY };
    event.currentTarget.setPointerCapture(event.pointerId);
  }

  function moveDrag(event: PointerEvent<HTMLCanvasElement>) {
    const pointer = drag.current;
    if (pointer?.id !== event.pointerId) return;
    const dx = event.clientX - pointer.x, dy = event.clientY - pointer.y;
    drag.current = { id: event.pointerId, x: event.clientX, y: event.clientY };
    setCamera(previous => rotated(previous, dx, dy));
  }

  return (
    <div className="matrix-orbit">
      <div className="matrix-orbit-header">
        <span id="matrix-orbit-hint">拖动或按方向键旋转视角</span>
        <button className="secondary-button" type="button" onClick={() => setCamera(homeCamera)}><RotateCcw size={14} /> 重置视角</button>
      </div>
      <canvas ref={canvas} tabIndex={0} role="img" aria-label="矩阵 A、B 和结果 C 的三维乘加演示"
        aria-describedby="matrix-orbit-hint" onPointerDown={beginDrag} onPointerMove={moveDrag}
        onLostPointerCapture={() => { drag.current = null; }}
        onKeyDown={event => {
          const offset = keyDirections[event.key];
          if (!offset) return;
          event.preventDefault();
          setCamera(previous => rotated(previous, offset[0], offset[1]));
        }} />
    </div>
  );
}
