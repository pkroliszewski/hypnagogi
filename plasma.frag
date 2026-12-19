#version 330
uniform sampler2D firstMap, nextMap, memoryImage, hud, activity, trails;
uniform vec2 size;
uniform sampler2D panel;
uniform vec2 memoryShift;
uniform vec4 panelRect;
uniform bool showPanel;
uniform vec4 look; // mist brightness, sharpness, scale, neural brightness
uniform float mistTime, neuralEdge;
uniform float time, fade, angle, envelope, intensity, power, memoryTint;
uniform vec4 wave; // speed, spacing, width, strength
uniform vec2 thresholds;
uniform bool showMemory, neural, plasmaEnabled, showTrails;
out vec4 color;

vec4 plasma(vec2 p) {
    float radius = length(p);
    float c = cos(angle), s = sin(angle);
    vec2 uv = mat2(c,s,-s,c) * p * min(size.x,size.y) / size + 0.5;
    uv = 1.0 - abs(mod(uv, 2.0) - 1.0);
    vec2 n = mix(texture(firstMap, uv).rg, texture(nextMap, uv).rg, fade);
    float warped = radius + dot(n,vec2(0.105,0.045)) * min(radius*10.0,1.0);
    float phase = (warped + time*wave.x) * 6.2831853 / wave.y;
    float k = wave.y / (6.2831853 * wave.z);
    float ring = wave.w * exp((cos(phase)-1.0)*k*k)
               * clamp(0.28 + dot(n,vec2(0.85,0.45)),0.0,1.0);
    float center = pow(max(1.0-2.0*radius,0.0),power);
    float pulse = intensity * center * (0.64 + 0.36*sin(n.x*2.5))
                * envelope * clamp(0.82+0.55*n.y,0.45,1.0);
    float tint = 0.35*sin(time*0.8+n.x*n.y*3.0);
    vec3 rgb = (-10.0 + vec3(35,190,250)*min(pulse+ring,1.0) + vec3(30,40,20)*tint)/255.0;
    return vec4(clamp(rgb,0.0,1.0),pulse);
}

void main() {
    vec2 xy = vec2(gl_FragCoord.x,size.y-gl_FragCoord.y);
    vec2 p = (xy-0.5*size)/min(size.x,size.y);
    vec4 field = vec4(0.0);
    if (!neural) {
        field = max(plasma(p),plasma(p*0.5));
    } else {
        vec4 cell = texture(activity,xy/size);
        vec2 uv = xy/size;
        vec2 drift = vec2(sin(0.33*mistTime+4.0*p.y),cos(0.29*mistTime+5.0*p.x));
        uv += (0.034*drift + 0.065*cell.gb)*(4.0*uv*(1.0-uv));
        uv = 0.5+(uv-0.5)/look.z;
        uv = 1.0-abs(mod(uv,2.0)-1.0);
        float cloud = mix(texture(firstMap,uv).r,texture(nextMap,uv).r,fade);
        float light = 0.60*cell.r + 0.50*cell.b + 0.42*cell.a;
        // Change neural contrast around a fixed midpoint, leaving the mist untouched.
        float reveal = 0.48*cell.a + 0.45*cell.b;
        if (neuralEdge != 1.0) {
            vec2 signal = clamp(vec2(light, reveal), 0.0, 1.0);
            vec2 lo = pow(signal, vec2(neuralEdge));
            vec2 hi = pow(1.0-signal, vec2(neuralEdge));
            vec2 shaped = lo / (lo + hi * pow(0.4, neuralEdge-1.0));
            light = shaped.x;
            reveal = shaped.y;
        }
        float mist = plasmaEnabled ? (0.12+0.65*cell.b)*look.x*smoothstep(-0.22,0.62,0.20+(cloud-0.20)*look.y) : 0.0;
        field.rgb = vec3(0.075,0.68,1.0)*light*look.w*(0.23+0.77*envelope)
                  + vec3(0.02,0.43,0.85)*mist;
        field.a = envelope*reveal;
    }
    vec3 rgb = field.rgb;
    if (showTrails) {
        // Keep the memory mask intact. Foreground light occludes the trails.
        float behind = 1.0-smoothstep(0.03,0.46,field.b);
        float trace = texture(trails,xy/size).r;
        rgb += vec3(0.025,0.15,0.26)*trace*behind*(0.55+0.45*envelope);
    }
    if (showMemory) {
        vec2 src = vec2(textureSize(memoryImage,0));
        vec2 uv = (xy-size*0.5)/(src*max(size.x/src.x,size.y/src.y))+0.5;
        float coverage = 1.0;
        if (any(notEqual(memoryShift,vec2(0)))) {
            uv -= memoryShift*size/(src*max(size.x/src.x,size.y/src.y));
            // Fade only at the source boundary, without stretching or tiling the image.
            vec2 edge = min(uv,1.0-uv);
            coverage = smoothstep(0.0,0.02,min(edge.x,edge.y));
        }
        vec3 imageRGB = texture(memoryImage,uv).rgb;
        float lum = dot(imageRGB,vec3(0.2126,0.7152,0.0722));
        imageRGB = mix(imageRGB,lum*vec3(35,190,250)/255.0,memoryTint);
        rgb = mix(rgb,imageRGB,coverage*smoothstep(thresholds.x,thresholds.y,field.a));
    }
    float strip = float(textureSize(hud,0).y)/2.0;
    if (xy.y < strip || xy.y >= size.y-strip) {
        float y = xy.y < strip ? xy.y : xy.y-size.y+2.0*strip;
        vec4 ui = texelFetch(hud,ivec2(xy.x,y),0);
        rgb = mix(rgb,ui.rgb,ui.a);
    }
    if (showPanel) {
        vec2 pos = (xy-panelRect.xy)/panelRect.zw;
        if (all(greaterThanEqual(pos,vec2(0))) && all(lessThan(pos,vec2(1)))) {
            vec4 ui = texture(panel,pos);
            rgb = mix(rgb,ui.rgb,ui.a);
        }
    }
    color = vec4(rgb,1.0);
}
