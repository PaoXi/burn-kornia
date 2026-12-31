// Draws a photo as a surface in 3D, given the depth of each pixel. Plain WebGL 2.

const VERTEX = `#version 300 es
layout(location = 0) in vec3 point;
layout(location = 1) in vec2 uv;
uniform vec3 pivot;
uniform vec2 angle;  // around the vertical, then around the horizontal axis
uniform vec2 scale;  // focal length relative to half the size of the view
uniform float back;  // how far the camera steps back
out vec2 texel;
void main() {
  vec3 p = point - pivot;
  vec2 s = sin(angle), c = cos(angle);
  p = vec3(c.x * p.x + s.x * p.z, p.y, c.x * p.z - s.x * p.x);
  p = vec3(p.x, c.y * p.y - s.y * p.z, s.y * p.y + c.y * p.z);
  p.z += pivot.z + back;
  p.y += pivot.y;
  // x to the right, y down, z away from the camera, to clip space with z from 0.1 to 400.
  gl_Position = vec4(p.x * scale.x, -p.y * scale.y, (p.z * 400.1 - 80.0) / 399.9, p.z);
  texel = uv;
}`;

const FRAGMENT = `#version 300 es
precision mediump float;
in vec2 texel;
uniform sampler2D photo;
out vec4 color;
void main() { color = texture(photo, texel); }`;

// Neighbouring pixels whose depths differ by more than this factor are at the edge of an object.
// Leave a gap there: nobody has seen what is behind it. The pixels right next to the edge are
// left out too, because their depth is a mix of both sides.
const TEAR = 1.06;
const MARGIN = 1; // pixels
const LIMIT = [0.65, 0.35]; // largest angles, in radians

export class View3D {
  constructor(canvas) {
    this.canvas = canvas;
    this.angle = [0, 0];
    this.count = 0;
    this.frame = 0;

    const gl = (this.gl = canvas.getContext("webgl2", { antialias: true }));
    if (!gl) throw new Error("this browser does not offer WebGL 2, which draws the 3D view");
    const program = gl.createProgram();
    for (const [type, source] of [[gl.VERTEX_SHADER, VERTEX], [gl.FRAGMENT_SHADER, FRAGMENT]]) {
      const shader = gl.createShader(type);
      gl.shaderSource(shader, source);
      gl.compileShader(shader);
      gl.attachShader(program, shader);
    }
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
      throw new Error(`3D view: ${gl.getProgramInfoLog(program)}`);
    }
    gl.useProgram(program);
    this.uniform = (name) => gl.getUniformLocation(program, name);

    this.pointBuffer = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.pointBuffer);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
    gl.enableVertexAttribArray(0);
    this.uvBuffer = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.uvBuffer);
    gl.vertexAttribPointer(1, 2, gl.FLOAT, false, 0, 0);
    gl.enableVertexAttribArray(1);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gl.createBuffer());
    gl.bindTexture(gl.TEXTURE_2D, gl.createTexture());
    for (const [key, value] of [
      [gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR],
      [gl.TEXTURE_MAG_FILTER, gl.LINEAR],
      [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE],
      [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE],
    ]) {
      gl.texParameteri(gl.TEXTURE_2D, key, value);
    }
    gl.enable(gl.DEPTH_TEST);
    gl.clearColor(0.051, 0.067, 0.09, 1);
    new ResizeObserver(() => this.draw()).observe(canvas);
  }

  /**
   * Show another photo, a canvas. Its depth, which you set next, has `width` x `height` pixels, and
   * so does the focal length. The photo itself can be sharper.
   */
  setPhoto(photo, width, height, focal) {
    Object.assign(this, { width, height, focal, count: 0 });
    this.points = new Float32Array(3 * width * height);
    this.indices = new Uint32Array(6 * (width - 1) * (height - 1));
    const uv = (this.uv = new Float32Array(2 * width * height));
    for (let i = 0; i < width * height; i++) {
      uv[2 * i] = ((i % width) + 0.5) / width;
      uv[2 * i + 1] = (Math.floor(i / width) + 0.5) / height;
    }
    const { gl } = this;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.uvBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, uv, gl.STATIC_DRAW);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, photo);
    gl.generateMipmap(gl.TEXTURE_2D);
    this.draw();
  }

  /** `depth(i)` is the depth of pixel `i`, counted row by row. */
  setDepth(depth) {
    const { gl, width, height, focal, points, indices } = this;
    for (let i = 0; i < width * height; i++) {
      const z = depth(i);
      points[3 * i] = (((i % width) - (width - 1) / 2) / focal) * z;
      points[3 * i + 1] = ((Math.floor(i / width) - (height - 1) / 2) / focal) * z;
      points[3 * i + 2] = z;
    }
    const torn = new Uint8Array(width * height);
    const z = (i) => points[3 * i + 2];
    const isEdge = (i, j) => Math.max(z(i), z(j)) > TEAR * Math.min(z(i), z(j));
    for (let y = 0; y + 1 < height; y++) {
      for (let x = 0; x + 1 < width; x++) {
        const a = y * width + x;
        if (!isEdge(a, a + 1) && !isEdge(a, a + width)) continue;
        for (let v = Math.max(0, y - MARGIN); v <= Math.min(height - 1, y + MARGIN); v++) {
          torn.fill(1, v * width + Math.max(0, x - MARGIN), v * width + Math.min(width, x + MARGIN + 1));
        }
      }
    }
    let count = 0;
    for (let y = 0; y + 1 < height; y++) {
      for (let x = 0; x + 1 < width; x++) {
        const a = y * width + x;
        const c = a + width;
        if (torn[a] || torn[a + 1] || torn[c] || torn[c + 1]) continue;
        indices.set([a, c, a + 1, a + 1, c, c + 1], count);
        count += 6;
      }
    }
    this.count = count;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.pointBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, points, gl.DYNAMIC_DRAW);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, indices.subarray(0, count), gl.DYNAMIC_DRAW);
    this.draw();
  }

  /** A copy of the surface as it is now, for `toGlb`. */
  mesh() {
    return { points: this.points.slice(), uv: this.uv, indices: this.indices.slice(0, this.count) };
  }

  turn(x, y) {
    this.angle = [x, y].map((v, i) => Math.min(LIMIT[i], Math.max(-LIMIT[i], v)));
    this.draw();
  }

  draw() {
    this.frame ||= requestAnimationFrame(() => {
      this.frame = 0;
      this.render();
    });
  }

  render() {
    const { gl, canvas, width, height, focal } = this;
    if (!width) return;
    const density = Math.min(window.devicePixelRatio, 2);
    canvas.width = Math.max(1, Math.round(canvas.clientWidth * density));
    canvas.height = Math.max(1, Math.round(canvas.clientHeight * density));
    gl.viewport(0, 0, canvas.width, canvas.height);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    // Fit the photo into the view. Turned views need more room than the photo itself.
    const zoom = 1.1 * Math.min(canvas.width / width, canvas.height / height);
    gl.uniform3f(this.uniform("pivot"), 0, 0, 3.6);
    gl.uniform2f(this.uniform("angle"), ...this.angle);
    gl.uniform2f(this.uniform("scale"), (zoom * 2 * focal) / canvas.width, (zoom * 2 * focal) / canvas.height);
    gl.uniform1f(this.uniform("back"), 1);
    gl.drawElements(gl.TRIANGLES, this.count, gl.UNSIGNED_INT, 0);
  }
}
