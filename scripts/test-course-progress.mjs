import assert from "node:assert/strict";
import { nextPhaseStep } from "../src/lib/courseProgress.ts";

const ids = ["data", "linear", "neuron", "loss", "gradient", "graph", "backprop", "xor", "mnist-data", "mnist-train", "mnist-evaluation", "handwriting", "deployment", "language-data", "language-train", "language-generate", "transformer-architecture", "transformer-train", "transformer-generate", "lora-basics", "lora-train", "lora-generate", "sft-data", "sft-train", "sft-chat", "dpo-data", "dpo-train", "dpo-compare", "grpo-rewards", "grpo-train", "grpo-compare"];
for (const phase of [[0,1,2,3,4], [5,6,7], [8,9,10], [11,12], [13,14,15], [16,17,18], [19,20,21], [22,23,24], [25,26,27], [28,29,30]]) {
  const last = phase.at(-1);
  const unrelated = ids.filter((_, index) => !phase.includes(index));
  const skipped = nextPhaseStep(last, unrelated, ids, phase);
  assert.deepEqual(skipped, { kind: "lesson", index: phase[0] }, "Finishing the last lesson first must lead back to the first missing lesson");
  const history = phase.slice(0, -1).map(index => ids[index]);
  const saved = [...history];
  assert.deepEqual(nextPhaseStep(last, history, ids, phase), { kind: "review" });
  assert.deepEqual(history, saved, "Inspecting eligibility must not record completion");
  assert.deepEqual(nextPhaseStep(last, [...history, ...history, "unknown"], ids, phase), { kind: "review" }, "Existing completion records remain valid");

  for (const start of phase) {
    const completed = [...unrelated];
    let current = start;
    for (let remaining = phase.length; remaining > 0; remaining--) {
      assert.ok(!completed.includes(ids[current]), "Continuation must skip completed lessons");
      const step = nextPhaseStep(current, completed, ids, phase);
      completed.push(ids[current]);
      if (remaining === 1) {
        assert.deepEqual(step, { kind: "review" }, "The final missing lesson must immediately open the phase review");
      } else {
        assert.equal(step.kind, "lesson");
        current = step.index;
        assert.ok(phase.includes(current), "Stay in the current phase until it is complete");
      }
    }
  }
  const fullHistory = phase.map(index => ids[index]);
  assert.deepEqual(nextPhaseStep(phase[0], fullHistory, ids, phase), { kind: "lesson", index: phase[1] }, "Completed phases support sequential revisits");
  assert.deepEqual(nextPhaseStep(last, fullHistory, ids, phase), { kind: "review" });
}
assert.deepEqual(nextPhaseStep(1, ["neuron"], ids, [0, 1, 2, 3, 4]), { kind: "lesson", index: 3 }, "Skip completed lessons before wrapping to an earlier gap");
assert.deepEqual(nextPhaseStep(0, ids, ids, []), { kind: "unavailable" });
assert.deepEqual(nextPhaseStep(99, ids, ids, [99]), { kind: "unavailable" });
assert.deepEqual(nextPhaseStep(0, ids, ids, [0, 99]), { kind: "unavailable" });
assert.deepEqual(nextPhaseStep(0, ids, ids, [5, 6, 7]), { kind: "unavailable" });
console.log("Course progress: sequential and out-of-order completion, reviews, restored records and invalid phases passed across all ten phases.");
