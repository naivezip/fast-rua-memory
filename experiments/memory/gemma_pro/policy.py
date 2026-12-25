"""Simulation only. Embed RGB observations and persist them alongside each task checkpoint."""

import json
import re
import subprocess
from dataclasses import replace
from pathlib import Path

import numpy as np
from fast_rua_memory.hook import subject
from PIL import Image
from rua_harness.vision.sam3_client import Sam3Client
from supplement.matrix import VisualStore
from supplement.study import match, rotate

MODEL = "google/embeddinggemma-2"
THRESHOLD = 0.95


def residual(xyz, yaw):
    return rotate(xyz, -float(yaw or 0))


def target(instruction):
    name = instruction.strip().lower().strip(" .")
    name = re.sub(
        r"^(?:pick up|pick|put|place|grab|move|open|close|push|turn on|take|lift|switch on) (?:both )?(?:the |a |an )?",
        "",
        name,
    )
    name = re.split(
        r"\s+(?:on|in|into|onto|from|inside|between|next to|to the|and|atop|above|under|beside)\s+", name, maxsplit=1
    )[0]
    if "black bowl" in name:
        return "black bowl"
    return name or instruction.lower()


def crop(view, mask):
    mask = np.asarray(mask, bool)
    y, x = np.nonzero(mask)
    if len(y) < 32 or len(y) > 0.6 * mask.size:
        return None
    pts = view.points(mask)
    if len(pts) < 24:
        return None
    size = np.sort(np.diff(np.percentile(pts, [3, 97], axis=0), axis=0)[0])
    if not np.isfinite(size).all() or size[0] <= 0:
        return None
    image = np.where(mask[:, :, None], view.image, 128)[y.min() : y.max() + 1, x.min() : x.max() + 1].copy()
    return image, size.tolist()


def unique_candidate(entries, confirmed):
    eligible = [entry for ident, entry in entries if ident in confirmed]
    return eligible[0] if len(eligible) == 1 else None


def record(c, *values):
    c.execute("INSERT INTO visual_observations VALUES(?,?,?,?,?,?,?,?)", values)


class GemmaStore(VisualStore):
    def __init__(self, path, mode, profile="libero"):
        super().__init__(path, mode, {})
        self.profile = profile
        self.folder = Path(path).parent
        self.worker = None
        self.sam = None
        self.audit = {}
        self.conn.execute("""CREATE TABLE IF NOT EXISTS visual_observations(
           obs TEXT PRIMARY KEY,episode TEXT,entity TEXT,shape TEXT,embed_model TEXT,embed_dim INTEGER,
           entity_vec_blob BLOB,phrase TEXT)""")
        self.gallery = {}
        for row in self.conn.execute("SELECT * FROM visual_observations ORDER BY rowid"):
            if (row["embed_model"], row["embed_dim"]) != (MODEL, 256):
                raise ValueError("embedding space changed")
            vec = np.frombuffer(row["entity_vec_blob"], dtype="<f4")
            self.vectors[row["obs"]] = vec
            if row["shape"]:
                self.gallery.setdefault(row["entity"], (np.array(json.loads(row["shape"])), vec))

    def index(self, k, obs, vec, size):
        v = np.asarray(vec, dtype="<f4")
        if v.shape != (256,) or not np.isfinite(v).all() or abs(np.linalg.norm(v) - 1) > 0.001:
            raise ValueError("invalid Gemma vector")
        idx = match(self.gallery.values(), size, v, THRESHOLD) if size is not None else None
        if idx is None:
            entity = ("visual-" if size is not None else "unresolved-") + obs
            if size is not None:
                self.gallery[entity] = (np.array(size), v)
        else:
            entity = list(self.gallery)[idx]
        self.vectors[obs] = v
        self.obs = obs
        self._push(
            record,
            obs,
            self.episode,
            entity,
            json.dumps(size) if size is not None else None,
            MODEL,
            256,
            v.tobytes(),
            k.phrase,
        )
        return replace(k, entity=entity)

    def encode(self, k, image, size, src):
        if self.worker is None:
            self.worker = subprocess.Popen(
                ["bash", "supplement/encode.sh", "gemma", "worker"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                text=True,
            )
        tag = f"{self.episode}-{len(self.vectors)}"
        path = self.folder / (tag + ".png")
        Image.fromarray(image).save(path)
        self.worker.stdin.write(json.dumps([str(path), k.phrase]) + "\n")
        self.worker.stdin.flush()
        for line in self.worker.stdout:
            if line.startswith("VECTOR "):
                ms, vec = json.loads(line[7:])
                key = self.index(k, tag, vec, size)
                self.audit["observations"].append(dict(obs=tag, source=src, entity=key.entity, ms=ms, shape=size))
                return key
        raise RuntimeError("Gemma child exited")

    def start(self, session, audit):
        self.audit = audit
        self.views = {}
        self.base = subject(target(session.instruction))
        audit.update(frame="object-local", observations=[], yaw_deg=[])
        if self.arm == "B2":
            self.obs = self.episode
            return self.base
        audit.update(encoder=MODEL, dim=256, threshold=THRESHOLD)
        if self.sam is None:
            self.sam = Sam3Client("http://127.0.0.1:19790")
        view = session.host.views()["agentview"]
        masks = self.sam.segment(view.image, text=self.base.phrase, max_masks=2, min_score=0.35)
        product = crop(view, masks[0].mask) if len(masks) == 1 else None
        if product:
            return self.encode(self.base, *product, "start_mask")
        # Reacquire a previously verified grasp using broad mask prompts only when unambiguous.
        if self.gallery:
            self.flush()
            if self.arm == "B1":
                known = {
                    r[0]
                    for r in self.conn.execute("""SELECT DISTINCT entity FROM action_telemetry
                  WHERE outcome='OK' AND holding=1 AND abs(dx)<=.05 AND abs(dy)<=.05 AND abs(dz)<=.05
                  AND abs(dyaw)<=30 AND episode NOT IN (SELECT episode FROM quarantine)""")
                }
            else:
                known = {r[0] for r in self.conn.execute("SELECT entity FROM prior_versions WHERE status='active'")}
            if known:
                word = self.base.phrase
                for token, category in [
                    ("soup", "can"),
                    ("tomato sauce", "can"),
                    ("ketchup", "bottle"),
                    ("salad dressing", "bottle"),
                    ("bbq", "bottle"),
                    ("juice", "box"),
                    ("milk", "box"),
                    ("cheese", "box"),
                    ("butter", "box"),
                    ("pudding", "box"),
                ]:
                    if token in word:
                        word = category
                        break
                else:
                    word = word.split()[-1]
                choices = []
                for mask in self.sam.segment(view.image, text=word, max_masks=8, min_score=0.35):
                    product = crop(view, mask.mask)
                    if product is None:
                        continue
                    k = self.encode(self.base, *product, "candidate")
                    choices.append((k.entity, (k, self.obs)))
                selected = unique_candidate(choices, known)
                if selected:
                    key, self.obs = selected
                    audit["reacquired"] = True
                    return key
        return self.encode(self.base, view.image, None, "start_full")

    def measured(self, session, obj):
        if self.arm == "B2":
            return
        self.views.pop(obj.id, None)
        for cam in ("agentview", "wrist"):
            mask = obj.masks.get(cam)
            if mask is None:
                continue
            view = session.host.views().get(cam)
            if view is None or obj.step != view.step:
                continue
            product = crop(view, mask.pixels)
            if product:
                self.views[obj.id] = (*product, "measure_" + cam)
                break

    def grasp(self, obj):
        self.audit["yaw_deg"].append(obj.grip_yaw)
        if self.arm == "B2":
            return self.base
        product = self.views.get(obj.id)
        if product:
            return self.encode(self.base, *product)
        # Without a valid measurement mask, do not borrow another object's exact identity.
        self.obs = self.opening_obs
        return replace(self.base, entity="unconfirmed-" + self.episode + "-" + str(obj.id))

    def close(self):
        try:
            super().close()
        finally:
            if self.sam:
                self.sam.close()
            if self.worker:
                self.worker.stdin.close()
                self.worker.wait(timeout=60)
                self.worker.stdout.close()
