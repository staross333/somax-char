// HairDeck hair on a fitted body: geometry from /api/jobs/<id>/hair/<name> (scripts/hair.py) plus the VRM 0.x
// spring-bone update (UniVRM VRMSpringBoneLogic, MIT, as ported in HairDeck's hairdeck/spring/sim.py).
// HairDeck runs it without gravity, so hair would tilt with the head. We add only the change of gravity relative to
// the head: nothing while the head is upright (the generated shape already hangs), a pull back toward the vertical
// when it tilts. gravity = 1 lets a strand that hangs straight down at rest stay vertical; 0 is HairDeck's behaviour.
// The caller supplies delta(joint) -> Matrix4, the rest -> current world transform of a body joint.
import * as THREE from "three";

const STEP = 1 / 60;
const DRAG = 0.4, HIT = 0.006;  // drag as in HairDeck's VRM export; hit radius suits the mesh-sized colliders below
const TELEPORT = 0.12;          // m per frame: a clip wrapping around or a view change restarts the simulation

export class HairRig {
  constructor(buffer) {
    const n = new DataView(buffer).getUint32(0, true);
    const h = this.info = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 4, n)));
    let off = 4 + n;
    const take = (Type, count) => { const a = new Type(buffer, off, count); off += count * 4; return a; };
    const nv = h.verts;
    this.rest = take(Float32Array, nv * 3);
    const color = take(Float32Array, nv * 3);
    const index = take(Uint32Array, h.tris * 3);
    this.chain = take(Int32Array, nv);
    this.seg = take(Uint32Array, nv);
    this.seg2 = take(Uint32Array, nv);
    this.w = take(Float32Array, nv);
    this.alpha = take(Float32Array, nv);

    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.BufferAttribute(this.rest.slice(), 3));
    geo.setAttribute("color", new THREE.BufferAttribute(color, 3));
    geo.setIndex(new THREE.BufferAttribute(index, 1));
    this.material = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.75, metalness: 0,
                                                     side: THREE.DoubleSide, flatShading: true });
    this.mesh = new THREE.Mesh(geo, this.material);

    this.chains = h.chains.map((c) => {
      const J = c.joints.map((p) => new THREE.Vector3(...p));
      const dir = [], len = [];
      for (let k = 0; k + 1 < J.length; k++) {
        const d = J[k + 1].clone().sub(J[k]);
        len.push(d.length()); dir.push(d.normalize());
      }
      return { J, dir, len, stiffness: c.stiffness,
               cur: len.map(() => new THREE.Vector3()), prev: len.map(() => new THREE.Vector3()),
               heads: len.map(() => new THREE.Vector3()), M: len.map(() => new THREE.Matrix4()) };
    });

    this.colliders = h.colliders.map((c) => ({ joint: c.joint, local: new THREE.Vector3(...c.c), r: c.r,
                                               now: new THREE.Vector3() }));
    // how close each joint may get to each collider: never push it further out than where it rests
    for (const c of this.chains) {
      c.limit = c.len.map((_, k) => Float32Array.from(this.colliders, (s) => Math.min(s.r + HIT, c.J[k + 1].distanceTo(s.local))));
    }

    const lines = new THREE.BufferGeometry();
    const nseg = this.chains.reduce((a, c) => a + c.len.length, 0);
    lines.setAttribute("position", new THREE.BufferAttribute(new Float32Array(nseg * 6), 3));
    this.lines = new THREE.LineSegments(lines, new THREE.LineBasicMaterial({ color: 0xff8a1f, depthTest: false }));
    this.lines.renderOrder = 10;

    this.group = new THREE.Group();
    this.group.add(this.mesh, this.lines);
    this.mesh.frustumCulled = this.lines.frustumCulled = false;
    this.mesh.matrixAutoUpdate = false;
    this.lastHead = new THREE.Vector3();
    this.deformed = false;
    this.needsReset = true;
    this.time = 0;
    this._drawLines(null);
  }

  dispose() {
    this.mesh.geometry.dispose(); this.material.dispose();
    this.lines.geometry.dispose(); this.lines.material.dispose();
  }

  _reset(H) {
    for (const c of this.chains) {
      c.cur.forEach((p, k) => p.copy(c.J[k + 1]).applyMatrix4(H));
      c.prev.forEach((p, k) => p.copy(c.cur[k]));
    }
    this.time = STEP;  // one step right away so that the bone frames exist
    this.needsReset = false;
  }

  _simulate(H, stiffScale, gravity) {
    const rootQ = new THREE.Quaternion(), parentQ = new THREE.Quaternion(), swing = new THREE.Quaternion();
    H.decompose(new THREE.Vector3(), rootQ, new THREE.Vector3());
    const down = new THREE.Vector3(0, -1, 0), sag = new THREE.Vector3();
    const head = new THREE.Vector3(), rest = new THREE.Vector3(), next = new THREE.Vector3(), v = new THREE.Vector3();
    const unit = new THREE.Vector3(1, 1, 1), back = new THREE.Matrix4();
    for (const c of this.chains) {
      parentQ.copy(rootQ);
      head.copy(c.J[0]).applyMatrix4(H);
      for (let k = 0; k < c.len.length; k++) {
        rest.copy(c.dir[k]).applyQuaternion(parentQ);
        // relative to the frame `rest` comes from: a parent that already hangs back down needs no further pull
        sag.copy(down).applyQuaternion(parentQ).negate().add(down);
        next.copy(c.cur[k]).sub(c.prev[k]).multiplyScalar(1 - DRAG).add(c.cur[k])
          .addScaledVector(rest, c.stiffness * stiffScale * STEP)
          .addScaledVector(sag, c.stiffness * gravity * STEP);
        next.sub(head).setLength(c.len[k]).add(head);
        const limit = c.limit[k];
        for (let s = 0; s < this.colliders.length; s++) {
          const centre = this.colliders[s].now;
          if (next.distanceToSquared(centre) < limit[s] * limit[s]) {
            next.sub(centre).setLength(limit[s]).add(centre);
            next.sub(head).setLength(c.len[k]).add(head);
          }
        }
        c.prev[k].copy(c.cur[k]); c.cur[k].copy(next);
        v.copy(next).sub(head).normalize();
        parentQ.premultiply(swing.setFromUnitVectors(rest, v));
        // rest point -> current: head + R (p - J[k])
        c.heads[k].copy(head);
        c.M[k].compose(head, parentQ, unit).multiply(back.makeTranslation(-c.J[k].x, -c.J[k].y, -c.J[k].z));
        head.copy(next);
      }
    }
  }

  _deform(H) {
    const pos = this.mesh.geometry.attributes.position, out = pos.array, R = this.rest, h = H.elements;
    for (let i = 0; i < this.chain.length; i++) {
      const x = R[3 * i], y = R[3 * i + 1], z = R[3 * i + 2];
      let ox = h[0] * x + h[4] * y + h[8] * z + h[12];
      let oy = h[1] * x + h[5] * y + h[9] * z + h[13];
      let oz = h[2] * x + h[6] * y + h[10] * z + h[14];
      const ci = this.chain[i], w = this.w[i];
      if (ci >= 0 && w > 0) {
        const c = this.chains[ci], a = this.alpha[i];
        const m = c.M[this.seg[i]].elements, m2 = c.M[this.seg2[i]].elements;
        const fx = a * (m[0] * x + m[4] * y + m[8] * z + m[12]) + (1 - a) * (m2[0] * x + m2[4] * y + m2[8] * z + m2[12]);
        const fy = a * (m[1] * x + m[5] * y + m[9] * z + m[13]) + (1 - a) * (m2[1] * x + m2[5] * y + m2[9] * z + m2[13]);
        const fz = a * (m[2] * x + m[6] * y + m[10] * z + m[14]) + (1 - a) * (m2[2] * x + m2[6] * y + m2[10] * z + m2[14]);
        ox += w * (fx - ox); oy += w * (fy - oy); oz += w * (fz - oz);
      }
      out[3 * i] = ox; out[3 * i + 1] = oy; out[3 * i + 2] = oz;
    }
    pos.needsUpdate = true;
  }

  // H = null: chains at rest, in the mesh's own frame
  _drawLines(H) {
    const pos = this.lines.geometry.attributes.position;
    let o = 0;
    const a = new THREE.Vector3(), b = new THREE.Vector3();
    for (const c of this.chains) {
      for (let k = 0; k < c.len.length; k++) {
        if (H) { a.copy(c.heads[k]); b.copy(c.cur[k]); } else { a.copy(c.J[k]); b.copy(c.J[k + 1]); }
        pos.array.set([a.x, a.y, a.z, b.x, b.y, b.z], o);
        o += 6;
      }
    }
    pos.needsUpdate = true;
  }

  update(delta, dt, { physics, stiffness, gravity = 0 }) {
    const H = delta(this.info.head_joint);
    if (!physics || !this.chains.length) {  // rigid: the whole hair follows the head
      if (this.deformed) {
        this.mesh.geometry.attributes.position.array.set(this.rest);
        this.mesh.geometry.attributes.position.needsUpdate = true;
        this._drawLines(null);
        this.deformed = false;
      }
      this.mesh.matrix.copy(H);
      this.lines.matrixAutoUpdate = false;
      this.lines.matrix.copy(H);
      this.needsReset = true;
      return;
    }
    this.mesh.matrix.identity();
    this.lines.matrix.identity();
    const root = new THREE.Vector3().setFromMatrixPosition(H);
    if (root.distanceTo(this.lastHead) > TELEPORT) this.needsReset = true;
    this.lastHead.copy(root);
    if (this.needsReset) this._reset(H);
    else this.time = Math.min(this.time + dt, 4 * STEP);
    if (this.time < STEP) return;
    for (const s of this.colliders) s.now.copy(s.local).applyMatrix4(delta(s.joint));
    for (; this.time >= STEP; this.time -= STEP) this._simulate(H, stiffness, gravity);
    this._deform(H);
    this._drawLines(H);
    this.deformed = true;
  }
}
