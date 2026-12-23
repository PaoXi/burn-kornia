// Shared by the demo pages.

export const $ = (id) => document.getElementById(id);

export async function hasGpu() {
  return Boolean(navigator.gpu && (await navigator.gpu.requestAdapter().catch(() => null)));
}

export function unsupported(reason) {
  $("demo").hidden = true;
  $("reason").textContent = reason;
  $("unsupported").hidden = false;
}

export function whyNoGpu() {
  const agent = navigator.userAgent;
  if (agent.includes("Firefox/") && /Linux|X11/.test(agent) && !agent.includes("Android")) {
    return (
      "This demo needs WebGPU, which Firefox on Linux does not turn on by default yet. " +
      "Chrome may work. To try it in Firefox, open about:config, set dom.webgpu.enabled and " +
      "gfx.webgpu.ignore-blocklist to true, and reload this page."
    );
  }
  if (navigator.gpu) {
    return (
      "This browser has WebGPU, but found no graphics card that it can use. " +
      "Updating the graphics driver or trying another browser may help."
    );
  }
  return (
    "This demo needs WebGPU, and this browser does not offer it. Current versions of Chrome, Edge " +
    "and Safari do, and so does Firefox on Windows and on Macs with Apple silicon."
  );
}

export function draw(canvas, rgba) {
  const image = new ImageData(new Uint8ClampedArray(rgba), canvas.width, canvas.height);
  canvas.getContext("2d").putImageData(image, 0, 0);
}
