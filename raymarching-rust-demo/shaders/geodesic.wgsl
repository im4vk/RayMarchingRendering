@group(0) @binding(0)
var outImage: texture_storage_2d<rgba8unorm, write>;

struct CameraData {
    camPos: vec3<f32>, _pad0: f32,
    camRight: vec3<f32>, _pad1: f32,
    camUp: vec3<f32>, _pad2: f32,
    camForward: vec3<f32>, _pad3: f32,
    tanHalfFov: f32,
    aspect: f32,
    moving: u32,
    _pad4: u32,
};
@group(0) @binding(1)
var<uniform> cam: CameraData;

struct DiskData {
    disk_r1: f32,
    disk_r2: f32,
    disk_num: f32,
    thickness: f32,
};
@group(0) @binding(2)
var<uniform> disk: DiskData;

struct ObjectsBlock {
    num_objects: i32,
    _pad0: vec3<i32>,
    pos_radius: array<vec4<f32>, 16>,
    color: array<vec4<f32>, 16>,
    mass: array<vec4<f32>, 16>,
    pad_tail: vec4<f32>,
    pad_tail2: vec4<f32>,
};
@group(0) @binding(3)
var<uniform> objects: ObjectsBlock;

const SagA_rs: f32 = 1.269e10;
const D_LAMBDA: f32 = 1e7;
const ESCAPE_R: f32 = 1e30;

var<private> objectColor: vec4<f32>;
var<private> hitCenter: vec3<f32>;
var<private> hitRadius: f32;

struct Ray {
    x: f32, y: f32, z: f32,
    r: f32, theta: f32, phi: f32,
    dr: f32, dtheta: f32, dphi: f32,
    E: f32, L: f32,
};

fn initRay(pos: vec3<f32>, dir: vec3<f32>) -> Ray {
    var ray: Ray;
    ray.x = pos.x; ray.y = pos.y; ray.z = pos.z;
    ray.r = length(pos);
    ray.theta = acos(pos.z / ray.r);
    ray.phi = atan2(pos.y, pos.x);

    let dx = dir.x; let dy = dir.y; let dz = dir.z;
    ray.dr     = sin(ray.theta)*cos(ray.phi)*dx + sin(ray.theta)*sin(ray.phi)*dy + cos(ray.theta)*dz;
    ray.dtheta = (cos(ray.theta)*cos(ray.phi)*dx + cos(ray.theta)*sin(ray.phi)*dy - sin(ray.theta)*dz) / ray.r;
    ray.dphi   = (-sin(ray.phi)*dx + cos(ray.phi)*dy) / (ray.r * sin(ray.theta));

    ray.L = ray.r * ray.r * sin(ray.theta) * ray.dphi;
    let f = 1.0 - SagA_rs / ray.r;
    let dt_dL = sqrt((ray.dr*ray.dr)/f + ray.r*ray.r*(ray.dtheta*ray.dtheta + sin(ray.theta)*sin(ray.theta)*ray.dphi*ray.dphi));
    ray.E = f * dt_dL;
    return ray;
}

fn intercept(ray: Ray, rs: f32) -> bool { return ray.r <= rs; }

fn interceptObject(ray: Ray) -> bool {
    let P = vec3<f32>(ray.x, ray.y, ray.z);
    for (var i: i32 = 0; i < objects.num_objects; i = i + 1) {
        let center = objects.pos_radius[i].xyz;
        let radius = objects.pos_radius[i].w;
        if (distance(P, center) <= radius) {
            objectColor = objects.color[i];
            hitCenter = center;
            hitRadius = radius;
            return true;
        }
    }
    return false;
}

fn geodesicRHS(ray: Ray, out_d1: ptr<function, vec3<f32>>, out_d2: ptr<function, vec3<f32>>) {
    let r = ray.r; let theta = ray.theta;
    let dr = ray.dr; let dtheta = ray.dtheta; let dphi = ray.dphi;
    let f = 1.0 - SagA_rs / r;
    let dt_dL = ray.E / f;

    (*out_d1) = vec3<f32>(dr, dtheta, dphi);
    var d2 = vec3<f32>(0.0);
    d2.x = - (SagA_rs / (2.0 * r*r)) * f * dt_dL * dt_dL
         + (SagA_rs / (2.0 * r*r * f)) * dr * dr
         + r * (dtheta*dtheta + sin(theta)*sin(theta)*dphi*dphi);
    d2.y = -2.0*dr*dtheta/r + sin(theta)*cos(theta)*dphi*dphi;
    d2.z = -2.0*dr*dphi/r - 2.0*cos(theta)/(sin(theta)) * dtheta * dphi;
    (*out_d2) = d2;
}

fn rk4Step(rayIn: ptr<function, Ray>, dL: f32) {
    var ray = (*rayIn);
    var k1a: vec3<f32>;
    var k1b: vec3<f32>;
    geodesicRHS(ray, &k1a, &k1b);

    ray.r      = ray.r + dL * k1a.x;
    ray.theta  = ray.theta + dL * k1a.y;
    ray.phi    = ray.phi + dL * k1a.z;
    ray.dr     = ray.dr + dL * k1b.x;
    ray.dtheta = ray.dtheta + dL * k1b.y;
    ray.dphi   = ray.dphi + dL * k1b.z;

    ray.x = ray.r * sin(ray.theta) * cos(ray.phi);
    ray.y = ray.r * sin(ray.theta) * sin(ray.phi);
    ray.z = ray.r * cos(ray.theta);

    (*rayIn) = ray;
}

fn crossesEquatorialPlane(oldPos: vec3<f32>, newPos: vec3<f32>) -> bool {
    let crossed = (oldPos.y * newPos.y < 0.0);
    let r = length(vec2<f32>(newPos.x, newPos.z));
    return crossed && (r >= disk.disk_r1 && r <= disk.disk_r2);
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = textureDimensions(outImage);
    if (gid.x >= dims.x || gid.y >= dims.y) { return; }

    let u = (2.0 * (f32(gid.x) + 0.5) / f32(dims.x) - 1.0) * cam.aspect * cam.tanHalfFov;
    let v = (1.0 - 2.0 * (f32(gid.y) + 0.5) / f32(dims.y)) * cam.tanHalfFov;
    let dir = normalize(u * cam.camRight - v * cam.camUp + cam.camForward);
    var ray = initRay(cam.camPos, dir);

    var color = vec4<f32>(0.0);
    var prevPos = vec3<f32>(ray.x, ray.y, ray.z);
    var lambda = 0.0;

    var hitBlackHole = false;
    var hitDisk = false;
    var hitObj = false;

    let steps: i32 = 60000;

    for (var i: i32 = 0; i < steps; i = i + 1) {
        if (intercept(ray, SagA_rs)) { hitBlackHole = true; break; }
        rk4Step(&ray, D_LAMBDA);
        lambda = lambda + D_LAMBDA;

        let newPos = vec3<f32>(ray.x, ray.y, ray.z);
        if (crossesEquatorialPlane(prevPos, newPos)) { hitDisk = true; break; }
        if (interceptObject(ray)) { hitObj = true; break; }
        prevPos = newPos;
        if (ray.r > ESCAPE_R) { break; }
    }

    if (hitDisk) {
        let r = length(vec3<f32>(ray.x, ray.y, ray.z)) / disk.disk_r2;
        let diskColor = vec3<f32>(1.0, r, 0.2);
        color = vec4<f32>(diskColor, r);
    } else if (hitBlackHole) {
        color = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    } else if (hitObj) {
        let P = vec3<f32>(ray.x, ray.y, ray.z);
        let N = normalize(P - hitCenter);
        let V = normalize(cam.camPos - P);
        let ambient = 0.1;
        let diff = max(dot(N, V), 0.0);
        let intensity = ambient + (1.0 - ambient) * diff;
        let shaded = objectColor.rgb * intensity;
        color = vec4<f32>(shaded, objectColor.a);
    } else {
        color = vec4<f32>(0.0);
    }

    textureStore(outImage, vec2<i32>(i32(gid.x), i32(gid.y)), color);
}
