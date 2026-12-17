#version 330
uniform sampler2D firstMap, nextMap, memoryImage, hud;
uniform vec2 size;
uniform float time, fade, angle, envelope, intensity, power, memoryTint;
uniform vec4 wave; // speed, spacing, width, strength
uniform vec2 thresholds;
uniform bool showMemory;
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
    vec4 field = max(plasma(p),plasma(p*0.5));
    vec3 rgb = field.rgb;
    if (showMemory) {
        vec2 src = vec2(textureSize(memoryImage,0));
        vec2 uv = (xy-size*0.5)/(src*max(size.x/src.x,size.y/src.y))+0.5;
        vec3 imageRGB = texture(memoryImage,uv).rgb;
        float lum = dot(imageRGB,vec3(0.2126,0.7152,0.0722));
        imageRGB = mix(imageRGB,lum*vec3(35,190,250)/255.0,memoryTint);
        rgb = mix(rgb,imageRGB,smoothstep(thresholds.x,thresholds.y,field.a));
    }
    float strip = float(textureSize(hud,0).y)/2.0;
    if (xy.y < strip || xy.y >= size.y-strip) {
        float y = xy.y < strip ? xy.y : xy.y-size.y+2.0*strip;
        vec4 ui = texelFetch(hud,ivec2(xy.x,y),0);
        rgb = mix(rgb,ui.rgb,ui.a);
    }
    color = vec4(rgb,1.0);
}
