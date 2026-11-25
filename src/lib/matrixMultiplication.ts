type Shape = { rows: number; inner: number; columns: number };
export type MatrixProduct = Shape & (
  { source: "example" } | { source: "custom"; left: number[][]; right: number[][] }
);
export type MatrixValue = number | bigint;
export type MultiplicationTerm = { previous: MatrixValue; product: number };

export interface MultiplicationProgress {
  row: number;
  column: number;
  terms: number;
  sum: MatrixValue;
  results: ReadonlyMap<string, MatrixValue>;
  lastTerm?: MultiplicationTerm;
}

const exampleValues = [1, 2, -1, 0, 3];

export function exampleMatrixProduct(rows: number, inner: number, columns: number): MatrixProduct {
  if (![rows, inner, columns].every(size => Number.isSafeInteger(size) && size > 0)) {
    throw new Error("矩阵尺寸必须是可表示的正整数。");
  }
  return { source: "example", rows, inner, columns };
}

function parseMatrix(text: string, name: string) {
  const lines = text.trim().split(/\r?\n/).filter(line => line.trim());
  if (!lines.length) throw new Error(`请填写矩阵 ${name}。`);
  const matrix = lines.map((line, index) => line.trim().split(/[\s,，]+/).map(token => {
    const value = Number(token);
    if (!/^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?$/i.test(token) || !Number.isFinite(value)) {
      throw new Error(`矩阵 ${name} 的第 ${index + 1} 行含有无效数字。`);
    }
    return value;
  }));
  if (matrix.some(row => row.length !== matrix[0].length)) {
    throw new Error(`矩阵 ${name} 的每行必须有相同数量的元素。`);
  }
  return matrix;
}

export function customMatrixProduct(leftText: string, rightText: string): MatrixProduct {
  const left = parseMatrix(leftText, "A");
  const right = parseMatrix(rightText, "B");
  if (left[0].length !== right.length) throw new Error("A 的列数必须等于 B 的行数。");
  return { source: "custom", rows: left.length, inner: right.length, columns: right[0].length, left, right };
}

export function leftEntry(product: MatrixProduct, row: number, inner: number) {
  if (product.source === "custom") return product.left[row][inner];
  return exampleValues[(row % 5 + inner % 5) % 5];
}

export function rightEntry(product: MatrixProduct, inner: number, column: number) {
  if (product.source === "custom") return product.right[inner][column];
  return exampleValues[(2 * (inner % 5) + column % 5 + 1) % 5];
}

export function matrixCellKey(row: number, column: number) {
  return `${row},${column}`;
}

export function visibleMatrixIndices(size: number, focus: number) {
  const count = Math.min(4, size);
  const start = Math.max(0, Math.min(focus - 1, size - count));
  return Array.from({ length: count }, (_, offset) => start + offset);
}

export function startMultiplication(
  product: MatrixProduct,
  row = 0,
  column = 0,
  results: MultiplicationProgress["results"] = new Map(),
): MultiplicationProgress {
  return { row, column, terms: 0, sum: product.source === "example" ? 0n : 0, results };
}

export function multiplicationFinished(product: MatrixProduct, progress: MultiplicationProgress) {
  return progress.terms === product.inner && progress.row === product.rows - 1 && progress.column === product.columns - 1;
}

function storeSum(progress: MultiplicationProgress) {
  const results = new Map(progress.results);
  results.set(matrixCellKey(progress.row, progress.column), progress.sum);
  return { ...progress, results };
}

export function advanceMultiplication(product: MatrixProduct, progress: MultiplicationProgress): MultiplicationProgress {
  if (multiplicationFinished(product, progress)) return progress;
  let next = progress;
  if (next.terms === product.inner) {
    const column = next.column + 1;
    next = column === product.columns
      ? startMultiplication(product, next.row + 1, 0, next.results)
      : startMultiplication(product, next.row, column, next.results);
  }

  const { row, column, terms, sum } = next;
  const term = leftEntry(product, row, terms) * rightEntry(product, terms, column);
  const updated = {
    ...next,
    terms: terms + 1,
    sum: typeof sum === "bigint" ? sum + BigInt(term) : sum + term,
    lastTerm: { previous: sum, product: term },
  };
  return updated.terms === product.inner ? storeSum(updated) : updated;
}

function exampleDotProduct(product: MatrixProduct, row: number, column: number) {
  // Example entries repeat every five terms, so even the largest preview only needs one cycle.
  let cycle = 0n;
  let tail = 0n;
  for (let inner = 0; inner < 5; inner++) {
    const term = BigInt(leftEntry(product, row, inner) * rightEntry(product, inner, column));
    cycle += term;
    if (inner < product.inner % 5) tail += term;
  }
  return cycle * (BigInt(product.inner) / 5n) + tail;
}

export function finishMatrixCell(product: MatrixProduct, progress: MultiplicationProgress) {
  if (progress.terms === product.inner) return progress;
  if (progress.terms === product.inner - 1) return advanceMultiplication(product, progress);
  const { row, column } = progress;
  const complete = { ...progress, terms: product.inner, lastTerm: undefined };
  if (product.source === "example") {
    return storeSum({ ...complete, sum: exampleDotProduct(product, row, column) });
  }
  let sum = Number(progress.sum);
  for (let inner = progress.terms; inner < product.inner; inner++) {
    sum += product.left[row][inner] * product.right[inner][column];
  }
  return storeSum({ ...complete, sum });
}
