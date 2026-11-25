import assert from "node:assert/strict";
import {
  advanceMultiplication, customMatrixProduct, exampleMatrixProduct, finishMatrixCell,
  leftEntry, matrixCellKey, multiplicationFinished, rightEntry,
  startMultiplication, visibleMatrixIndices,
} from "../src/lib/matrixMultiplication.ts";

const product = customMatrixProduct("1 2 3\n4, 5, 6", "1，0\n0 1\n1 1");
let progress = startMultiplication(product);
progress = advanceMultiplication(product, progress);
assert.deepEqual([progress.row, progress.column, progress.terms, progress.sum], [0, 0, 1, 1]);
assert.deepEqual(progress.lastTerm, { previous: 0, product: 1 });
const finishedInBulk = finishMatrixCell(product, progress);
assert.equal(finishedInBulk.sum, 4);
assert.equal(finishedInBulk.lastTerm, undefined, "Bulk completion should avoid describing it as a single multiply-add");
assert.equal(progress.results.size, 0, "Completing a cell must preserve the previous snapshot");
for (let step = 1; step < 12; step++) progress = advanceMultiplication(product, progress);
assert.ok(multiplicationFinished(product, progress));
assert.deepEqual([...progress.results], [["0,0", 4], ["0,1", 5], ["1,0", 10], ["1,1", 11]]);
assert.equal(advanceMultiplication(product, progress), progress);
const revisited = startMultiplication(product, 0, 1, progress.results);
assert.equal(revisited.results.get(matrixCellKey(1, 1)), 11);
assert.equal(advanceMultiplication(product, revisited).sum, 0);

const decimal = customMatrixProduct("-1.25", "2e1");
const negativeTerm = finishMatrixCell(decimal, startMultiplication(decimal));
assert.equal(negativeTerm.sum, -25);
assert.deepEqual(negativeTerm.lastTerm, { previous: 0, product: -25 });
const sample = exampleMatrixProduct(2, 3, 2);
let sampleStep = advanceMultiplication(sample, startMultiplication(sample));
sampleStep = advanceMultiplication(sample, sampleStep);
assert.deepEqual(sampleStep.lastTerm, { previous: 2n, product: 0 });
assert.equal(finishMatrixCell(sample, sampleStep).lastTerm.previous, 2n);
assert.throws(() => customMatrixProduct("1 2", "0 1"), /列数必须等于/);
assert.throws(() => customMatrixProduct("1 2\n3", "1\n2"), /相同数量/);
assert.throws(() => customMatrixProduct("Infinity", "1"), /无效数字/);
assert.throws(() => exampleMatrixProduct(2, 3.5, 4), /正整数/);

for (let size = 1; size <= 11; size++) {
  const example = exampleMatrixProduct(5, size, 5);
  for (let row = 0; row < example.rows; row++) {
    for (let column = 0; column < example.columns; column++) {
      let expected = 0;
      for (let k = 0; k < size; k++) expected += leftEntry(example, row, k) * rightEntry(example, k, column);
      assert.equal(finishMatrixCell(example, startMultiplication(example, row, column)).sum, BigInt(expected));
    }
  }
}
const huge = exampleMatrixProduct(1e12, 1e12, 1e12);
const last = startMultiplication(huge, huge.rows - 1, huge.columns - 1);
assert.equal(finishMatrixCell(huge, last).sum, 1_200_000_000_000n);
assert.deepEqual(visibleMatrixIndices(huge.rows, last.row), [1e12 - 4, 1e12 - 3, 1e12 - 2, 1e12 - 1]);
console.log("Matrix multiplication: playback, custom data, shape validation, and lazy large examples passed.");
