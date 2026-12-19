#version 330
// RGBA: local charge, fatigue, lingering glow, reinforced activity.
uniform sampler2D previous, fibers, nextFibers, memoryImage;
uniform vec4 transport; // reach, damping, persistence, stimulus
uniform float time, envelope, phase, turbulence;
uniform bool showMemory;
uniform vec2 focus, lastFocus;
uniform vec2 memoryShift;
out vec4 state;

void main() {
    vec2 size = vec2(textureSize(previous,0));
    vec2 uv = gl_FragCoord.xy / size;
    vec2 p = (uv-0.5)*size/min(size.x,size.y);
    vec4 history = texture(previous,uv);
    // Deform the paths with the recent discharge and slow drift of the medium.
    vec2 drift = 0.035*vec2(sin(time*0.68+4.0*p.y),cos(time*0.52+5.0*p.x));
    vec2 coord = uv + (drift + 0.042*history.gb) * (4.0*uv*(1.0-uv));
    vec4 tissue = mix(texture(fibers,coord),texture(nextFibers,coord),smoothstep(0.0,1.0,phase));
    float angle = time*0.52 + turbulence*(dot(tissue.xy,vec2(4.5,2.0)) + 1.8*history.g);
    vec2 axis = vec2(cos(angle),sin(angle));
    // Carry the afterglow with the discharge. Fatigue stays where it was deposited.
    vec2 stepUV = 0.42*axis/size;
    vec4 old = texture(previous,uv-stepUV);
    vec2 side = vec2(-axis.y,axis.x);
    // Gather upstream charge from nearby paths and two longer oblique connections.
    vec2 stepSize = transport.x/size;
    float local = texture(previous,uv-axis*1.6*stepSize).r;
    float left = texture(previous,uv-(9.0*axis+5.0*side)*stepSize).r;
    float right = texture(previous,uv-(12.0*axis-6.0*side)*stepSize).r;
    float incoming = 0.52*local + 0.48*mix(left,right,clamp(0.5+tissue.w,0.0,1.0));
    float cue = 0.0;
    if (showMemory) {
        vec2 src = vec2(textureSize(memoryImage,0));
        vec2 pos = (uv-0.5-memoryShift)*size/(src*max(size.x/src.x,size.y/src.y))+0.5;
        if (all(greaterThanEqual(pos,vec2(0))) && all(lessThanEqual(pos,vec2(1))))
            cue = dot(texture(memoryImage,pos).rgb,vec3(0.2126,0.7152,0.0722))-0.5;
    }
    // Hand off activity gradually, leaving the previous source free to disperse.
    float age = fract(time/1.65);
    vec2 origin = p + 0.065*tissue.zw;
    vec2 offset = origin-focus + 0.06*(age-0.4)*axis;
    vec2 tail = origin-lastFocus + 0.06*(age+0.6)*axis;
    float handoff = smoothstep(0.0,0.34,age);
    float burst = mix(exp(-dot(tail,tail)*82.0),exp(-dot(offset,offset)*82.0),handoff);
    float source = transport.w*burst*(0.024+0.086*envelope)*(1.0-0.62*history.g);
    float gain = clamp(0.50+1.25*tissue.z+0.75*tissue.w+0.36*envelope*cue,0.0,1.0);
    float u = old.r;
    float excitation = source + 0.31*incoming + 0.19*gain*u;
    float loss = transport.y*(0.39 + 0.24*history.g);
    float charge = clamp(u + excitation*(1.0-u) - loss*u,0.0,1.0);
    float fatigue = mix(history.g,clamp(5.0*charge,0.0,1.0),0.009);
    float trace = mix(old.b,charge,0.075/transport.z);
    // Incoming charge can briefly reveal a second patch after the source fades.
    float reinforced = smoothstep(0.065,0.235,charge + 0.50*gain*incoming)
                     * (0.32+0.68*gain);
    state = vec4(charge,fatigue,trace,mix(old.a,reinforced,0.09));
}
