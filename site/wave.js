/**
 * Custom WebGL1 liquid-wave silk surface shader for AetherML.
 * Domain-warped fluid wave ribbons + finite-difference surface normals +
 * bright sculptural specular silk folds over deep abyssal steel. Zero dependencies.
 */
(function () {
  "use strict";

  var VERTEX_SHADER = [
    "attribute vec2 aPosition;",
    "varying vec2 vUv;",
    "void main() {",
    "  vUv = aPosition * 0.5 + 0.5;",
    "  gl_Position = vec4(aPosition, 0.0, 1.0);",
    "}"
  ].join("\n");

  var FRAGMENT_SHADER = [
    "#ifdef GL_FRAGMENT_PRECISION_HIGH",
    "precision highp float;",
    "#else",
    "precision mediump float;",
    "#endif",
    "",
    "uniform vec2 uResolution;",
    "uniform float uTime;",
    "uniform vec2 uPointer;",
    "uniform float uIntensity;",
    "",
    "varying vec2 vUv;",
    "",
    "float hash21(vec2 p) {",
    "  p = fract(p * vec2(123.34, 456.21));",
    "  p += dot(p, p + 45.32);",
    "  return fract(p.x * p.y);",
    "}",
    "",
    "float waveHeight(vec2 p, float t) {",
    "  vec2 warp = vec2(",
    "    sin(p.y * 1.55 + t * 0.36) * 0.34 + cos(p.x * 0.95 - t * 0.24) * 0.22,",
    "    cos(p.x * 1.35 - t * 0.30) * 0.32 + sin(p.y * 0.90 + t * 0.22) * 0.20",
    "  );",
    "  vec2 q = p + warp;",
    "  float h = 0.0;",
    "  h += sin(q.x * 1.45 + q.y * 1.05 + t * 0.52) * 0.46;",
    "  h += sin(q.x * 2.25 - q.y * 1.65 - t * 0.41 + 1.2) * 0.28;",
    "  h += cos(q.x * 0.85 + q.y * 2.55 + t * 0.33 + 2.4) * 0.22;",
    "  h += sin(q.x * 3.60 + q.y * 2.20 - t * 0.58) * 0.10;",
    "  return h;",
    "}",
    "",
    "void main() {",
    "  vec2 aspect = vec2(uResolution.x / max(uResolution.y, 1.0), 1.0);",
    "  vec2 p = (vUv - 0.5) * aspect * 2.20;",
    "  p += (uPointer - 0.5) * vec2(0.30, -0.22);",
    "",
    "  float eps = 0.014;",
    "  float h0 = waveHeight(p, uTime);",
    "  float hx = waveHeight(p + vec2(eps, 0.0), uTime);",
    "  float hy = waveHeight(p + vec2(0.0, eps), uTime);",
    "",
    "  vec3 normal = normalize(vec3((h0 - hx) * 2.85, (h0 - hy) * 2.85, eps * 2.4));",
    "  vec3 viewDir = normalize(vec3(-p * 0.14, 1.0));",
    "",
    "  vec3 keyDir = normalize(vec3(0.58, 0.44, 0.68));",
    "  vec3 rimDir = normalize(vec3(-0.72, 0.36, 0.58));",
    "",
    "  float diffuse = max(dot(normal, keyDir), 0.0);",
    "  vec3 halfKey = normalize(keyDir + viewDir);",
    "  float specKey = pow(max(dot(normal, halfKey), 0.0), 18.0);",
    "  vec3 halfRim = normalize(rimDir + viewDir);",
    "  float specRim = pow(max(dot(normal, halfRim), 0.0), 10.0);",
    "  float fresnel = pow(1.0 - max(dot(normal, viewDir), 0.0), 2.4);",
    "",
    "  // Sculptural flowing silk folds so the wave silhouette reads immediately.",
    "  float ribbon = smoothstep(0.08, 0.92, abs(sin(h0 * 2.45 + p.x * 0.45 - p.y * 0.32 + uTime * 0.18)));",
    "  float silkFold = pow(clamp(1.0 - abs(h0 * 0.85), 0.0, 1.0), 2.2);",
    "",
    "  vec3 abyss = vec3(0.016, 0.075, 0.145);",
    "  vec3 tealWave = vec3(0.045, 0.305, 0.435);",
    "  vec3 cerulean = vec3(0.110, 0.545, 0.690);",
    "  vec3 warmAmber = vec3(0.955, 0.515, 0.195);",
    "  vec3 champagne = vec3(1.000, 0.845, 0.560);",
    "",
    "  float crest = smoothstep(-0.55, 0.68, h0);",
    "  vec3 color = mix(abyss, tealWave, crest * 0.86 + diffuse * 0.44);",
    "  color = mix(color, cerulean, (ribbon * 0.52 + silkFold * 0.28) * 0.72);",
    "  color += cerulean * (fresnel * 0.50) * uIntensity;",
    "  color += warmAmber * (specRim * 0.52 + specKey * 0.48) * uIntensity;",
    "  color += champagne * (pow(specKey, 2.0) * 0.46) * uIntensity;",
    "",
    "  // Keep bottom-left gentle for typography while letting right/center waves shine.",
    "  float edgeGlow = smoothstep(1.45, 0.20, length((vUv - vec2(0.68, 0.48)) * vec2(0.92, 1.08)));",
    "  color *= mix(0.68, 1.06, edgeGlow);",
    "",
    "  // Micro film grain dither prevents dark-mode gradient banding.",
    "  float grain = (hash21(gl_FragCoord.xy + fract(uTime) * 37.0) - 0.5) * 0.014;",
    "  color = clamp(color + grain, 0.0, 1.0);",
    "  gl_FragColor = vec4(color, 1.0);",
    "}"
  ].join("\n");

  function compile(gl, type, source) {
    var shader = gl.createShader(type);
    if (!shader) return null;
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
      gl.deleteShader(shader);
      return null;
    }
    return shader;
  }

  window.initLiquidWave = function initLiquidWave(canvas, options) {
    if (!canvas) return function () {};
    var opts = options || {};
    var host = canvas.parentElement || document.body;
    var gl = canvas.getContext("webgl", { alpha: false, antialias: false, depth: false, stencil: false, powerPreference: "low-power" })
      || canvas.getContext("experimental-webgl");

    if (!gl) {
      host.classList.add("wave-fallback");
      return function () {};
    }

    var vs = compile(gl, gl.VERTEX_SHADER, VERTEX_SHADER);
    var fs = compile(gl, gl.FRAGMENT_SHADER, FRAGMENT_SHADER);
    if (!vs || !fs) {
      host.classList.add("wave-fallback");
      return function () {};
    }

    var program = gl.createProgram();
    gl.attachShader(program, vs);
    gl.attachShader(program, fs);
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
      host.classList.add("wave-fallback");
      return function () {};
    }

    gl.useProgram(program);
    var buffer = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);

    var posLoc = gl.getAttribLocation(program, "aPosition");
    gl.enableVertexAttribArray(posLoc);
    gl.vertexAttribPointer(posLoc, 2, gl.FLOAT, false, 0, 0);

    var uRes = gl.getUniformLocation(program, "uResolution");
    var uTime = gl.getUniformLocation(program, "uTime");
    var uPointer = gl.getUniformLocation(program, "uPointer");
    var uIntensity = gl.getUniformLocation(program, "uIntensity");

    var reducedMotion = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    var pointerTarget = { x: 0.60, y: 0.44 };
    var pointerCurrent = { x: 0.60, y: 0.44 };
    var visible = true;
    var rafId = 0;
    var lastNow = performance.now();
    var elapsed = typeof opts.initialTime === "number" ? opts.initialTime : 4.2;
    var intensity = typeof opts.intensity === "number" ? opts.intensity : 1.0;

    function resize() {
      var rect = host.getBoundingClientRect();
      var maxDpr = window.innerWidth <= 768 ? 1.25 : 1.75;
      var dpr = Math.min(window.devicePixelRatio || 1, maxDpr);
      var w = Math.max(1, Math.floor(rect.width * dpr));
      var h = Math.max(1, Math.floor(rect.height * dpr));
      if (canvas.width !== w || canvas.height !== h) {
        canvas.width = w;
        canvas.height = h;
      }
      gl.viewport(0, 0, canvas.width, canvas.height);
    }

    function drawFrame() {
      pointerCurrent.x += (pointerTarget.x - pointerCurrent.x) * 0.05;
      pointerCurrent.y += (pointerTarget.y - pointerCurrent.y) * 0.05;
      gl.uniform2f(uRes, canvas.width, canvas.height);
      gl.uniform1f(uTime, elapsed);
      gl.uniform2f(uPointer, pointerCurrent.x, pointerCurrent.y);
      gl.uniform1f(uIntensity, intensity);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    }

    function tick(now) {
      rafId = 0;
      if (!visible || document.hidden || reducedMotion) return;
      var dt = Math.min(0.05, Math.max(0, (now - lastNow) * 0.001));
      lastNow = now;
      elapsed += dt;
      drawFrame();
      rafId = requestAnimationFrame(tick);
    }

    function start() {
      if (reducedMotion) {
        drawFrame();
        return;
      }
      if (!rafId && visible && !document.hidden) {
        lastNow = performance.now();
        rafId = requestAnimationFrame(tick);
      }
    }

    function stop() {
      if (rafId) {
        cancelAnimationFrame(rafId);
        rafId = 0;
      }
    }

    function onPointerMove(e) {
      var rect = host.getBoundingClientRect();
      if (!rect.width || !rect.height) return;
      pointerTarget.x = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
      pointerTarget.y = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
    }

    function onVisibility() {
      if (document.hidden) stop();
      else start();
    }

    var observer = null;
    if ("IntersectionObserver" in window) {
      observer = new IntersectionObserver(function (entries) {
        visible = entries[0] ? entries[0].isIntersecting : true;
        if (visible) start();
        else stop();
      }, { threshold: 0.01 });
      observer.observe(host);
    }

    window.addEventListener("resize", resize);
    host.addEventListener("pointermove", onPointerMove, { passive: true });
    document.addEventListener("visibilitychange", onVisibility);

    resize();
    drawFrame();
    start();

    return function destroy() {
      stop();
      if (observer) observer.disconnect();
      window.removeEventListener("resize", resize);
      host.removeEventListener("pointermove", onPointerMove);
      document.removeEventListener("visibilitychange", onVisibility);
    };
  };
})();
