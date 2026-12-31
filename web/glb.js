// Writes a photo with depth as a GLB file: a 3D model with its photo, in one binary file.
// https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html

const [FLOAT, UNSIGNED_INT] = [5126, 5125];
const [ARRAY_BUFFER, ELEMENT_ARRAY_BUFFER] = [34962, 34963];
const [LINEAR, LINEAR_MIPMAP_LINEAR, CLAMP_TO_EDGE] = [9729, 9987, 33071];

/**
 * `points` holds x (right), y (down) and z (away from the camera) for each vertex, `uv` its place
 * in the photo, `indices` three vertices per triangle, and `jpeg` the bytes of the photo.
 */
export function toGlb({ points, uv, indices }, jpeg) {
  // Leave out the vertices that no triangle uses.
  const place = new Int32Array(points.length / 3).fill(-1);
  const used = [];
  const triangles = new Uint32Array(indices.length);
  indices.forEach((vertex, i) => {
    if (place[vertex] < 0) place[vertex] = used.push(vertex) - 1;
    triangles[i] = place[vertex];
  });

  const position = new Float32Array(3 * used.length);
  const texel = new Float32Array(2 * used.length);
  used.forEach((vertex, i) => {
    // In GLB files y is up, and the camera looks along -z.
    const [x, y, z] = points.subarray(3 * vertex, 3 * vertex + 3);
    position.set([x, -y, -z], 3 * i);
    texel.set(uv.subarray(2 * vertex, 2 * vertex + 2), 2 * i);
  });
  const min = [Infinity, Infinity, Infinity];
  const max = [-Infinity, -Infinity, -Infinity];
  position.forEach((value, i) => {
    min[i % 3] = Math.min(min[i % 3], value);
    max[i % 3] = Math.max(max[i % 3], value);
  });

  // Every part starts at a multiple of four bytes.
  const padded = (length) => Math.ceil(length / 4) * 4;
  const parts = [position, texel, triangles, jpeg];
  let size = 0;
  const bufferViews = parts.map(({ byteLength }) => {
    const byteOffset = size;
    size += padded(byteLength);
    return { buffer: 0, byteOffset, byteLength };
  });
  bufferViews[0].target = bufferViews[1].target = ARRAY_BUFFER;
  bufferViews[2].target = ELEMENT_ARRAY_BUFFER;

  const json = new TextEncoder().encode(
    JSON.stringify({
      asset: { version: "2.0", generator: "burn-kornia" },
      scene: 0,
      scenes: [{ nodes: [0] }],
      // Turn around the middle of the scene, not around the camera.
      nodes: [{ name: "Photo", mesh: 0, translation: min.map((low, i) => -(low + max[i]) / 2) }],
      meshes: [
        { primitives: [{ attributes: { POSITION: 0, TEXCOORD_0: 1 }, indices: 2, material: 0 }] },
      ],
      materials: [
        {
          name: "Photo",
          pbrMetallicRoughness: { baseColorTexture: { index: 0 }, metallicFactor: 0 },
          doubleSided: true,
          extensions: { KHR_materials_unlit: {} }, // the light is already in the photo
        },
      ],
      extensionsUsed: ["KHR_materials_unlit"],
      textures: [{ source: 0, sampler: 0 }],
      images: [{ bufferView: 3, mimeType: "image/jpeg" }],
      samplers: [
        {
          magFilter: LINEAR,
          minFilter: LINEAR_MIPMAP_LINEAR,
          wrapS: CLAMP_TO_EDGE,
          wrapT: CLAMP_TO_EDGE,
        },
      ],
      accessors: [
        { bufferView: 0, componentType: FLOAT, count: used.length, type: "VEC3", min, max },
        { bufferView: 1, componentType: FLOAT, count: used.length, type: "VEC2" },
        { bufferView: 2, componentType: UNSIGNED_INT, count: triangles.length, type: "SCALAR" },
      ],
      bufferViews,
      buffers: [{ byteLength: size }],
    }),
  );

  // A header, then the JSON and the binary chunk, each with its length and type.
  const jsonSize = padded(json.length);
  const file = new Uint8Array(12 + 8 + jsonSize + 8 + size);
  const header = new DataView(file.buffer);
  const words = (at, values) => values.forEach((v, i) => header.setUint32(at + 4 * i, v, true));
  words(0, [0x46546c67, 2, file.length]); // "glTF"
  words(12, [jsonSize, 0x4e4f534a]); // "JSON"
  file.fill(0x20, 20 + json.length, 20 + jsonSize); // JSON is padded with spaces
  file.set(json, 20);
  words(20 + jsonSize, [size, 0x004e4942]); // "BIN"
  parts.forEach((part, i) => {
    const bytes = new Uint8Array(part.buffer, part.byteOffset, part.byteLength);
    file.set(bytes, 28 + jsonSize + bufferViews[i].byteOffset);
  });
  return file;
}
