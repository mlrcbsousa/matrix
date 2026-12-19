// The 3D view of the playground: A as a transform of space. The unit cube and
// its image under A, with the images of the three basis vectors. Every point is
// computed by the Rust library in boot.ts; this file only draws them.
import * as THREE from "three";
import { createKit, type Kit } from "./vendor/scene-kit";

export interface Space {
  /** The 8 corners of the unit cube after A, in the order of `CORNERS`. */
  corners: number[][];
  /** Where A sends î, ĵ and k̂. */
  basis: number[][];
  /** det A for a 2×2 or 3×3 A, else null. */
  det: number | null;
  colors: { fg: string; faint: string; fill: string; flip: string; i: string; j: string; k: string; bg: string };
}

export interface View3d {
  readonly canvas: HTMLCanvasElement;
  update(s: Space): void;
  dispose(): void;
}

export const CORNERS = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]];
const FACES = [0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 1, 5, 0, 5, 4, 3, 7, 6, 3, 6, 2, 0, 4, 7, 0, 7, 3, 1, 2, 6, 1, 6, 5];
const EDGES = [0, 1, 1, 2, 2, 3, 3, 0, 4, 5, 5, 6, 6, 7, 7, 4, 0, 4, 1, 5, 2, 6, 3, 7];
const LIMIT = 50;
const UP = new THREE.Vector3(0, 1, 0);

const clamp = (v: number) => Math.max(-LIMIT, Math.min(LIMIT, v));

function lines(points: number[][], index: number[], material: THREE.LineBasicMaterial | THREE.LineDashedMaterial) {
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.Float32BufferAttribute(index.flatMap((i) => points[i]), 3));

  return new THREE.LineSegments(g, material);
}

function mount(host: HTMLElement): View3d {
  const kit: Kit = createKit({ host, fov: 40, orbit: { target: { x: 0.5, y: 0.5, z: 0.5 }, minDistance: 1.5, maxDistance: 60, maxPolarAngle: Math.PI } });
  const { scene, camera } = kit;
  kit.renderer.toneMapping = THREE.NoToneMapping;

  const unit = lines(CORNERS, EDGES, new THREE.LineDashedMaterial({ dashSize: 0.08, gapSize: 0.06, transparent: true }));
  unit.computeLineDistances();
  scene.add(unit);

  const axes = new THREE.Group();
  scene.add(axes);

  const fill = new THREE.Mesh(new THREE.BufferGeometry(), new THREE.MeshBasicMaterial({ transparent: true, side: THREE.DoubleSide, depthWrite: false }));
  const edges = new THREE.LineSegments(new THREE.BufferGeometry(), new THREE.LineBasicMaterial());
  const arrows = [0, 1, 2].map(() => {
    const material = new THREE.MeshBasicMaterial();
    const shaft = new THREE.Mesh(new THREE.CylinderGeometry(0.03, 0.03, 1, 10), material);
    const tip = new THREE.Mesh(new THREE.SphereGeometry(0.08, 16, 12), material);
    scene.add(shaft, tip);

    return { shaft, tip };
  });
  scene.add(fill, edges);

  let units = 0;
  camera.position.set(3.2, 2.6, 4.2);

  function frame(extent: number) {
    const next = Math.max(2, Math.ceil(extent + 0.75));

    if (next === units) return;
    units = next;
    axes.clear();
    const grid = new THREE.GridHelper(units * 2, units * 2);
    (grid.material as THREE.Material).transparent = true;
    (grid.material as THREE.Material).opacity = 0.25;
    axes.add(grid);
    const dir = camera.position.clone().sub(kit.controls!.target).normalize();
    camera.position.copy(kit.controls!.target).addScaledVector(dir, units * 1.9);
    kit.controls!.update();
  }

  function update(s: Space) {
    const c = s.colors;

    kit.renderer.setClearColor(c.bg);
    (unit.material as THREE.LineDashedMaterial).color.set(c.fg);
    (unit.material as THREE.LineDashedMaterial).opacity = 0.7;

    const ok = s.corners.every((p) => p.every(Number.isFinite)) && s.basis.every((p) => p.every(Number.isFinite));
    fill.visible = edges.visible = ok;
    arrows.forEach((a) => (a.shaft.visible = a.tip.visible = ok));


    if (ok) {
      const pts = s.corners.map((p) => p.map(clamp));
      const g = new THREE.BufferGeometry();
      g.setAttribute("position", new THREE.Float32BufferAttribute(pts.flat(), 3));
      g.setIndex(FACES);
      fill.geometry.dispose();
      fill.geometry = g;
      (fill.material as THREE.MeshBasicMaterial).color.set(s.det !== null && s.det < 0 ? c.flip : c.fill);
      (fill.material as THREE.MeshBasicMaterial).opacity = 0.35;
      edges.geometry.dispose();
      edges.geometry = new THREE.BufferGeometry().setAttribute("position", new THREE.Float32BufferAttribute(EDGES.flatMap((i) => pts[i]), 3));
      (edges.material as THREE.LineBasicMaterial).color.set(c.fg);

      [c.i, c.j, c.k].forEach((col, n) => {
        const p = s.basis[n].map(clamp);
        const a = arrows[n];
        const to = new THREE.Vector3(p[0], p[1], p[2]);
        const length = to.length();

        a.shaft.visible = length > 1e-6;
        a.shaft.position.copy(to).multiplyScalar(0.5);
        a.shaft.scale.set(1, Math.max(length, 1e-6), 1);
        a.shaft.quaternion.setFromUnitVectors(UP, to.clone().normalize());
        (a.tip.material as THREE.MeshBasicMaterial).color.set(col);
        a.tip.position.copy(to);
      });
      frame(Math.max(1, ...pts.flat().map(Math.abs), ...s.basis.flat().map((v) => Math.abs(clamp(v)))));
    }

    kit.invalidate();
  }

  return { canvas: kit.canvas, update, dispose: () => kit.dispose() };
}

const api = { mount, CORNERS };
declare global {
  interface Window { matrix3d: typeof api }
}
window.matrix3d = api;
