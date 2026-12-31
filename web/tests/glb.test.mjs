import assert from "node:assert/strict";
import { test } from "node:test";
import { toGlb } from "../glb.js";

test("a triangle survives the trip into a GLB file", () => {
  // The first vertex is not used, and the photo has an odd length.
  const points = new Float32Array([9, 9, 9, -1, -1, 2, -1, 1, 2, 1, -1, 4]);
  const uv = new Float32Array([0.5, 0.5, 0, 0, 0, 1, 1, 0]);
  const jpeg = new Uint8Array([1, 2, 3, 4, 5]);
  const file = toGlb({ points, uv, indices: new Uint32Array([1, 2, 3]) }, jpeg);

  const view = new DataView(file.buffer);
  assert.equal(new TextDecoder().decode(file.subarray(0, 4)), "glTF");
  assert.equal(view.getUint32(8, true), file.length);
  const jsonSize = view.getUint32(12, true);
  const json = JSON.parse(new TextDecoder().decode(file.subarray(20, 20 + jsonSize)));
  const start = 28 + jsonSize;
  assert.equal(start % 4, 0);
  assert.equal(view.getUint32(start - 8, true), file.length - start);
  assert.equal(json.buffers[0].byteLength, file.length - start);

  const part = (i) => {
    const { byteOffset, byteLength } = json.bufferViews[i];
    return file.slice(start + byteOffset, start + byteOffset + byteLength);
  };
  // y is up and the camera looks along -z.
  const position = [...new Float32Array(part(0).buffer)];
  assert.deepEqual(position, [-1, 1, -2, -1, -1, -2, 1, 1, -4]);
  assert.deepEqual([...new Float32Array(part(1).buffer)], [0, 0, 0, 1, 1, 0]);
  assert.deepEqual([...new Uint32Array(part(2).buffer)], [0, 1, 2]);
  assert.deepEqual([...part(3)], [...jpeg]);
  assert.equal(json.accessors[0].count, 3);
  assert.deepEqual(json.accessors[0].min, [-1, -1, -4]);
  assert.deepEqual(json.accessors[0].max, [1, 1, -2]);
  assert.deepEqual(json.nodes[0].translation, [0, 0, 3]);
});
