#version 460 core

out vec2 vUv;

void main() {
    // Fullscreen triangle via gl_VertexID (no VBO needed)
    vec2 pos = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
    vUv = pos;
    gl_Position = vec4(pos * 2.0 - 1.0, 0.0, 1.0);
}
