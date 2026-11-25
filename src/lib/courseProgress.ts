type PhaseStep = { kind: "lesson"; index: number } | { kind: "review" } | { kind: "unavailable" };

/** Choose where to continue after recording the current lesson. */
export function nextPhaseStep(active: number, completed: readonly string[], lessonIds: readonly string[], phaseIndices: readonly number[]): PhaseStep {
  const validPhase = phaseIndices.length > 0 && phaseIndices.includes(active)
    && phaseIndices.every(index => Number.isInteger(index) && index >= 0 && index < lessonIds.length);
  if (!validPhase) return { kind: "unavailable" };

  const position = phaseIndices.indexOf(active);
  const following = phaseIndices.slice(position + 1);
  const nextUnfinished = [...following, ...phaseIndices.slice(0, position)].find(index => !completed.includes(lessonIds[index]));
  if (nextUnfinished !== undefined) return { kind: "lesson", index: nextUnfinished };

  // A learner revisiting a completed phase can still step through its lessons in order.
  if (completed.includes(lessonIds[active]) && following.length) return { kind: "lesson", index: following[0] };
  return { kind: "review" };
}
