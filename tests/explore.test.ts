import assert from "node:assert/strict";
import test from "node:test";
import {
  analyze,
  parsePassages,
  project,
  wordMap,
} from "../src/components/explore/similarity";

test("Explore ranks query matches and isolates an unrelated passage using original cosine distances", () => {
  const result = wordMap(
    ["a red fox", "red fox", "a grey wolf", "grey wolf", "electricity"],
    "fox",
  );
  const { groups, isolation } = analyze(result.matrix, 3);
  assert.equal(groups[0], groups[1]);
  assert.equal(groups[2], groups[3]);
  assert.notEqual(groups[0], groups[2]);
  assert.equal(isolation.indexOf(Math.max(...isolation)), 4);
  assert.ok(result.matches![1] > result.matches![2]);
  assert.deepEqual(project(result.matrix), project(result.matrix));
});
test("Explore avoids non-finite coordinates and duplicate groups for identical documents", () => {
  const result = wordMap(["same", "same", "same"], "");
  assert.equal(analyze(result.matrix, 3).centers.length, 1);
  assert.equal(project(result.matrix).explained, 0);
  assert.deepEqual(project(result.matrix).points[0], { x: 0, y: 0 });
  assert.throws(() => parsePassages("a\nb"));
  assert.throws(() => parsePassages("x\n".repeat(257)));
});

test("TF-IDF normalizes repeated words and assigns zero to unseen queries", () => {
  const result = wordMap(["one", "one one", "two"], "absent");
  assert.deepEqual(result.matches, [0, 0, 0]);
  assert.deepEqual(result.matrix, [
    [1, 1, 0],
    [1, 1, 0],
    [0, 0, 1],
  ]);
  const { points, explained } = project(result.matrix);
  assert.ok(Math.abs(explained - 1) < 1e-6);
  assert.deepEqual(points[0], points[1]);
  assert.throws(() => wordMap(["one", "two", "..."], ""));
});

test("PCA retains both axes for three orthogonal passages with equal eigenvalues", () => {
  const result = project(wordMap(["a", "b", "c"], "").matrix);
  assert.ok(Math.abs(result.explained - 1) < 1e-6);
  assert.ok(result.points.some((p) => Math.abs(p.y) > 0.1));
});
