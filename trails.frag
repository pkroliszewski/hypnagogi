#version 330
// Only a fading light field and the noise maps enter this pass.
uniform sampler2D history, firstMap, nextMap;
uniform float time, fade;
out float afterglow;

void main() {
    vec2 grid = vec2(textureSize(history,0));
    vec2 uv = gl_FragCoord.xy / grid;
    vec2 p = (uv-0.5)*grid/min(grid.x,grid.y);
    vec2 q = 0.5 + 0.54*(uv-0.5) + 0.07*vec2(sin(0.18*time),cos(0.21*time));
    vec2 n = mix(texture(firstMap,q).rg,texture(nextMap,q).rg,fade);
    // A broad current bends the trails without leaving a permanent pattern.
    float turn = 0.32*time + 1.1*sin(4.0*p.y+0.29*time) + 0.65*n.x;
    vec2 axis = vec2(cos(turn),sin(turn));
    vec2 upstream = uv - axis*(1.45+0.45*n.y)/grid;
    vec2 border = min(upstream,1.0-upstream);
    float old = texture(history,upstream).r * 0.989 * smoothstep(0.0,0.015,min(border.x,border.y));

    float ink = 0.0;
    for (int i=0; i<5; ++i) {
        float k = float(i);
        float t = time*(0.24+0.023*k)+k*2.4;
        vec2 center = vec2(0.35*sin(t),0.32*cos(1.47*t+k))*grid/min(grid.x,grid.y);
        vec2 d = p-center;
        float x = dot(d,axis)/0.052;
        float y = (dot(d,vec2(-axis.y,axis.x))+0.006*n.y)/0.008;
        float pulse = smoothstep(-0.65,0.85,sin(2.3*t+k));
        ink += pulse*exp(-x*x-y*y);
    }
    afterglow = old + (1.0-old)*min(0.12*ink,1.0);
}
