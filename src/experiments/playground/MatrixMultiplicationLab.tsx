import { Fragment, useEffect, useMemo, useState, type FormEvent } from "react";
import { Box, Pause, Play, RotateCcw, SkipForward, StepForward } from "lucide-react";
import {
  advanceMultiplication,
  customMatrixProduct,
  exampleMatrixProduct,
  finishMatrixCell,
  leftEntry,
  matrixCellKey,
  multiplicationFinished,
  rightEntry,
  startMultiplication,
  visibleMatrixIndices,
  type MatrixProduct,
} from "../../lib/matrixMultiplication";
import MatrixScene, { type MatrixView } from "./MatrixScene";
import "./matrix-multiplication.css";

const referenceLeft = "2 -1 3\n-4 5 -2";
const referenceRight = "1 -3 2\n4 0 -1\n-2 3 1";
const initialProduct = customMatrixProduct(referenceLeft, referenceRight);
const playbackStepMs = 1080;
const dimensions = [
  { key: "rows", label: "结果行数 m" },
  { key: "inner", label: "内维 k" },
  { key: "columns", label: "结果列数 n" },
] as const;

function MatrixPanel({ name, rows, columns, row, column, cell, showHighlights }: MatrixView & { showHighlights: boolean }) {
  const visibleRows = visibleMatrixIndices(rows, row);
  const visibleColumns = visibleMatrixIndices(columns, column);
  return (
    <figure className="matrix-lab-panel" data-matrix={name}>
      <div className="matrix-lab-table">
        <table aria-label={`矩阵 ${name}`} className="matrix-lab-plane">
          <tbody>
            {visibleRows.map(i => <tr key={i}>{visibleColumns.map(j => {
              const { value, highlight } = cell(i, j);
              return (
                <td key={j} data-highlight={showHighlights ? highlight : undefined} title={value?.toString()}
                  aria-label={`第 ${i + 1} 行第 ${j + 1} 列：${value ?? "待计算"}`}>
                  <span className="matrix-lab-symbol">
                    {value !== undefined ? value.toString().replace(/^-/, "−") : (
                      <><i>C</i><sub>{i + 1}{i >= 9 || j >= 9 ? "," : ""}{j + 1}</sub></>
                    )}
                  </span>
                </td>
              );
            })}</tr>)}
          </tbody>
        </table>
      </div>
      <figcaption><i>{name}</i> ({rows}×{columns})</figcaption>
      {(rows > 4 || columns > 4) && (
        <small>行 {visibleRows[0] + 1}–{visibleRows.at(-1)! + 1} · 列 {visibleColumns[0] + 1}–{visibleColumns.at(-1)! + 1}</small>
      )}
    </figure>
  );
}

function factor(value: number) {
  return value < 0 ? `(${value})` : String(value);
}

export default function MatrixMultiplicationLab() {
  const [product, setProduct] = useState(initialProduct);
  const [shape, setShape] = useState(() => inputDimensions(initialProduct));
  const [progress, setProgress] = useState(() => startMultiplication(initialProduct));
  const [is3D, setIs3D] = useState(false);
  const [running, setRunning] = useState(false);
  const [entryError, setEntryError] = useState("");
  const { row, column, terms, sum, results, lastTerm: transfer } = progress;
  const finished = multiplicationFinished(product, progress);
  const playing = running && !finished;
  const lastTerm = Math.max(0, terms - 1);
  const activeTerm = transfer !== undefined;
  const matrices = useMemo<MatrixView[]>(() => [
    { name: "A", rows: product.rows, columns: product.inner, row, column: lastTerm, cell: (i, k) => ({
      value: leftEntry(product, i, k),
      highlight: i === row ? activeTerm && k === lastTerm ? "active" : "selected" : undefined,
    }) },
    { name: "B", rows: product.inner, columns: product.columns, row: lastTerm, column, cell: (k, j) => ({
      value: rightEntry(product, k, j),
      highlight: j === column ? activeTerm && k === lastTerm ? "active" : "selected" : undefined,
    }) },
    { name: "C", rows: product.rows, columns: product.columns, row, column, cell: (i, j) => {
      const active = i === row && j === column;
      return { value: active && terms > 0 ? sum : results.get(matrixCellKey(i, j)), highlight: active ? "active" : undefined };
    } },
  ], [product, row, column, lastTerm, activeTerm, terms, sum, results]);

  useEffect(() => {
    if (!playing) return;
    const timer = window.setInterval(() => {
      if (!document.hidden) setProgress(current => advanceMultiplication(product, current));
    }, playbackStepMs);
    return () => window.clearInterval(timer);
  }, [playing, product]);

  function loadProduct(next: MatrixProduct) {
    setProduct(next);
    setShape(inputDimensions(next));
    setProgress(startMultiplication(next));
    setRunning(false);
    setEntryError("");
  }

  function generate(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const [rows, inner, columns] = dimensions.map(({ key }) => Number(shape[key]));
    loadProduct(rows === initialProduct.rows && inner === initialProduct.inner && columns === initialProduct.columns
      ? initialProduct : exampleMatrixProduct(rows, inner, columns));
  }

  function importMatrices(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const fields = new FormData(event.currentTarget);
    try {
      loadProduct(customMatrixProduct(String(fields.get("left")), String(fields.get("right"))));
    } catch (error) {
      setEntryError(error instanceof Error ? error.message : "无法读取矩阵。");
    }
  }

  function jump(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const fields = new FormData(event.currentTarget);
    setRunning(false);
    setProgress(current => startMultiplication(product, Number(fields.get("row")) - 1, Number(fields.get("column")) - 1, current.results));
  }

  function togglePlayback() {
    if (playing) {
      setRunning(false);
      return;
    }
    setProgress(current => advanceMultiplication(product, finished ? startMultiplication(product) : current));
    setRunning(true);
  }

  const matrixExpression = matrices.map((matrix, index) => (
    <Fragment key={matrix.name}>
      {index > 0 && <span className="matrix-lab-operator" aria-hidden="true">{index === 1 ? "×" : "="}</span>}
      <MatrixPanel {...matrix} showHighlights={terms > 0 || row > 0 || column > 0} />
    </Fragment>
  ));
  const equation = (
    <div className="matrix-lab-equation" role="status" aria-live={playing ? "off" : "polite"}>
      {terms > 0 && (
        <>
          <div>
            <small>{transfer ? "当前乘积" : "本格计算"}</small>
            {transfer ? (
              <span className="matrix-lab-formula">
                <b className="matrix-lab-factor-a">{factor(leftEntry(product, row, lastTerm))}</b>
                {" × "}<b className="matrix-lab-factor-b">{factor(rightEntry(product, lastTerm, column))}</b>
                {" = "}<strong>{transfer.product}</strong>
              </span>
            ) : <span>已汇总所有乘积</span>}
          </div>
          <div>
            <small>
              {terms === product.inner ? "结果" : "累加到"} C[{row + 1}, {column + 1}] ·{" "}
              <span className={product.inner < 1000 ? "matrix-lab-term-count" : undefined}>{terms} / {product.inner} 项</span>
            </small>
            <span className="matrix-lab-formula">
              {transfer && <>{transfer.previous.toString()} + {factor(transfer.product)}{" = "}</>}
              <strong>{sum.toString()}</strong>
            </span>
          </div>
        </>
      )}
    </div>
  );

  return (
    <div className="matrix-lab">
      <div className="matrix-lab-toolbar">
        <div className="matrix-lab-actions">
          <button className="primary-button" type="button" onClick={togglePlayback}>
            {playing ? <Pause size={16} /> : finished ? <RotateCcw size={16} /> : <Play size={16} />}
            {playing ? "暂停" : finished ? "重播" : "播放"}
          </button>
          <button className="secondary-button" type="button" disabled={playing || finished}
            onClick={() => setProgress(current => advanceMultiplication(product, current))}>
            <StepForward size={16} /> 单步乘加
          </button>
          <button className="secondary-button" type="button" disabled={playing || terms === product.inner}
            onClick={() => setProgress(current => finishMatrixCell(product, current))}>
            <SkipForward size={16} /> 算完本格
          </button>
        </div>
        <button className="secondary-button matrix-lab-view" type="button" aria-pressed={is3D} onClick={() => setIs3D(previous => !previous)}>
          <Box size={16} /> 3D 视图
        </button>
      </div>

      {is3D ? (
        <>
          {equation}
          <MatrixScene matrices={matrices} term={transfer} ready={terms === 0} />
          <div className="sr-only">{matrixExpression}</div>
        </>
      ) : (
        <section className="matrix-formula-board" aria-labelledby="matrix-formula-title">
          <h2 id="matrix-formula-title" lang="en">Matrix Multiplication</h2>
          <div className="matrix-lab-scene">{matrixExpression}</div>
          <div className="matrix-lab-dimensions">
            <span>内维匹配 {product.inner} = {product.inner} <span aria-hidden="true">✓</span></span>
            <span>结果尺寸 {product.rows} × {product.columns}</span>
          </div>
          {equation}
        </section>
      )}

      <form className="matrix-lab-size" onSubmit={generate}>
        {dimensions.map(({ key, label }) => (
          <label key={key}>{label}
            <input type="number" inputMode="numeric" min="1" max={Number.MAX_SAFE_INTEGER} step="1" required
              value={shape[key]} onChange={event => setShape({ ...shape, [key]: event.target.value })} />
          </label>
        ))}
        <button className="secondary-button" type="submit">生成示例</button>
      </form>

      <details className="matrix-lab-details">
        <summary>输入自己的矩阵</summary>
        <form onSubmit={importMatrices}>
          <div className="matrix-lab-inputs">
            <label>矩阵 A<textarea name="left" rows={3} placeholder={referenceLeft} required /></label>
            <label>矩阵 B<textarea name="right" rows={3} placeholder={referenceRight} required /></label>
          </div>
          <small>每行一组数字，用空格或逗号分隔。A 的列数须等于 B 的行数。</small>
          {entryError && <p className="matrix-lab-error" role="alert">{entryError}</p>}
          <button className="secondary-button" type="submit">应用矩阵</button>
        </form>
      </details>

      <details className="matrix-lab-details">
        <summary>定位结果格</summary>
        <form className="matrix-lab-jump" key={`${product.rows}:${product.columns}`} onSubmit={jump}>
          <label>行<input name="row" type="number" inputMode="numeric" min="1" max={product.rows} step="1" defaultValue="1" required /></label>
          <label>列<input name="column" type="number" inputMode="numeric" min="1" max={product.columns} step="1" defaultValue="1" required /></label>
          <button className="secondary-button" type="submit">定位</button>
        </form>
      </details>
    </div>
  );
}

function inputDimensions(product: MatrixProduct) {
  return { rows: String(product.rows), inner: String(product.inner), columns: String(product.columns) };
}
