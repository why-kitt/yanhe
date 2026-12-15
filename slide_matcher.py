"""Match observed slide states while retaining their original source frames.

Each page keeps its first canvas as an anchor and its most complete observed
state as the representative. An annotation may change without changing that
anchor. Small descriptors shortlist revisits before any full thumbnail work.
"""
from dataclasses import dataclass

import cv2
import numpy as np

from screen_content import (content_box, markers_equal, number_changed, page_marker,
                            presentation_controls)


@dataclass
class _Canvas:
    gray: np.ndarray
    ink_gray: np.ndarray
    coarse: np.ndarray
    ink: np.ndarray
    dilated: np.ndarray
    ink_count: int
    body_count: int
    marker: object
    annotations: np.ndarray
    controls: np.ndarray


class PageIndex:
    def __init__(self, cfg, equal):
        self.cfg = cfg
        self.equal = equal
        self.pages = []
        self.anchors = []
        self.best = []
        self._coarse = np.empty((32, 2, 576), np.int16)
        self._last = None
        self.comparisons = 0
        self.duplicates = 0
        self.replaced = 0
        self.variants = 0
        self.events = []

    def _canvas(self, gray):
        cfg = self.cfg
        x0, y0, x1, y1 = content_box(gray, cfg)
        # Canonical coordinates make borders and source resolution irrelevant.
        a = cv2.resize(gray[y0:y1, x0:x1], (cfg.width, round(cfg.width * 9 / 16)),
                       interpolation=cv2.INTER_AREA)
        # Imported teaching figures often use light handwriting on black paper.
        # Use the same containment rules after changing only analysis polarity.
        ink_gray=255-a if (a<80).mean()>.5 and (a>cfg.bright_threshold).mean()<cfg.bright_min_fraction else a
        background = cv2.blur(ink_gray, (cfg.background_kernel, cfg.background_kernel))
        ink = (ink_gray < cfg.ink_threshold) & (background > cfg.background_threshold)
        controls=presentation_controls(a)
        ink &= ~controls
        h = a.shape[0]
        body = ink[round(h * cfg.title_height):round(h * cfg.footer_top)]
        radius = max(1, round(cfg.width / 320))
        kernel = np.ones((radius * 2 + 1, radius * 2 + 1), np.uint8)
        annotations=getattr(gray,'annotations',None)
        if annotations is None:
            annotations=np.zeros_like(a,dtype=bool)
        else:
            annotations=cv2.resize(annotations[y0:y1,x0:x1].astype(np.uint8),(a.shape[1],a.shape[0]),interpolation=cv2.INTER_NEAREST)
            # Dense colour belongs to photographs and diagrams. Only sparse
            # coloured strokes are evidence of pen annotations.
            if annotations.mean()>.08:annotations[:]=0
            annotations=cv2.dilate(annotations,kernel).astype(bool)
        return _Canvas(a, ink_gray, cv2.resize(a, (32, 18), interpolation=cv2.INTER_AREA).astype(np.int16).ravel(),
                       ink, cv2.dilate((ink_gray < cfg.ink_threshold).astype(np.uint8), kernel).astype(bool),
                       int(ink.sum()), int(body.sum()), page_marker(gray if getattr(gray,'footer',None) is not None else a, cfg),annotations,controls)

    def _same(self, old, new, marker_match):
        a, b = old.gray, new.gray
        if np.array_equal(a, b):
            return True
        controls=old.controls|new.controls
        if controls.any():
            a,b=a.copy(),b.copy()
            a[controls]=b[controls]=255
        if marker_match and old.marker is not None and new.marker is not None:
            a, b = a.copy(), b.copy()
            for canvas in (old, new):
                x, y, right, bottom = canvas.marker[1]
                a[max(0, y-1):bottom+1, max(0, x-1):right+1] = 255
                b[max(0, y-1):bottom+1, max(0, x-1):right+1] = 255
        return self.equal(a, b, self.cfg)

    def _aligned(self, old, new, allow_resample=False):
        """Correct small capture displacement, never changing exported pixels."""
        if np.array_equal(old.gray, new.gray):
            return new
        radius = max(1, round(self.cfg.width / 320))
        a, b = old.gray, new.gray
        error = cv2.matchTemplate(b, a[radius:-radius, radius:-radius], cv2.TM_SQDIFF)
        _, _, location, _ = cv2.minMaxLoc(error)
        dx, dy = location[0] - radius, location[1] - radius
        if (dx or dy) and error[location[1], location[0]] < error[radius, radius] * .65:
            transform=np.float32([[1,0,-dx],[0,1,-dy]])
        elif allow_resample and np.abs(old.coarse-new.coarse).mean()<=6:
            # Full-screen/window transitions can resize the captured canvas by
            # one or two pixels. Require an observed matching number, a very
            # close image, and a tightly bounded affine fit before testing ink.
            try:
                correlation,warp=cv2.findTransformECC(a,b,np.eye(2,3,dtype=np.float32),
                    cv2.MOTION_AFFINE,(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,40,1e-5),None,5)
            except cv2.error:
                return new
            corners=np.float32([[0,0,1],[a.shape[1]-1,0,1],[0,a.shape[0]-1,1],
                                [a.shape[1]-1,a.shape[0]-1,1]])
            movement=np.max(np.abs(corners@warp.T-corners[:,:2]))
            if (correlation<.97 or not .99<=warp[0,0]<=1.01 or not .99<=warp[1,1]<=1.01
                    or max(abs(warp[0,1]),abs(warp[1,0]))>.002
                    or not .15<=movement<=radius*1.5):
                return new
            transform=cv2.invertAffineTransform(warp)
        else:
            return new
        shifted = cv2.warpAffine(b, transform, (b.shape[1], b.shape[0]),
                                 flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        result=self._canvas(shifted)
        result.marker=new.marker
        result.annotations=cv2.warpAffine(new.annotations.astype(np.uint8),transform,
                                         (b.shape[1],b.shape[0]),flags=cv2.INTER_NEAREST).astype(bool)
        result.controls|=cv2.warpAffine(new.controls.astype(np.uint8),transform,
                                      (b.shape[1],b.shape[0]),flags=cv2.INTER_NEAREST).astype(bool)
        return result

    def _pointer_erasures(self, old, erased):
        """Ignore tiny isolated pointer tips, preserving characters in text."""
        if not 0<np.count_nonzero(erased)<=12*(old.gray.shape[1]/320)**2:
            return erased
        count,labels,parts,_=cv2.connectedComponentsWithStats((old.ink_gray<self.cfg.ink_threshold).astype(np.uint8),8)
        scale=old.gray.shape[1]/320
        ignored=[]
        for i in np.unique(labels[erased]):
            if i==0:
                continue
            x,y,w,h,area=parts[i]
            if area>6*scale*scale or h>4*scale or w>2*scale or h<=w:
                continue
            # A digit/operator belongs to a nearby line of ink. A detached mouse
            # tip has a white moat; do not suppress sparse formula replacements.
            margin=max(3,round(3*scale))
            near=labels[max(0,y-margin):y+h+margin,max(0,x-margin):x+w+margin]
            if not np.any((near!=0)&(near!=i)):
                ignored.append(i)
        if 0<len(ignored)<=self.cfg.cursor_max_components:
            erased=erased&~np.isin(labels,ignored)
        return erased

    def _build(self, old, new, allow_sparse=False):
        """Old content survives; new strokes/objects may be arbitrarily gradual.

        A heading alone is insufficient evidence. Page numbers and replacement
        text veto a merge; tolerance only covers edges of existing strokes.
        """
        cfg = self.cfg
        a, b = old.ink_gray, new.ink_gray
        if not allow_sparse and old.body_count < a.size * cfg.match_min_body_ink:
            return False
        if old.ink_count < a.size * cfg.minimum_ink_fraction:
            return False
        if min(float((a > cfg.bright_threshold).mean()),
               float((b > cfg.bright_threshold).mean())) < cfg.bright_min_fraction:
            return False
        hh = max(1, round(a.shape[0] * cfg.title_height))
        heading_delta = cv2.absdiff(a[:hh], b[:hh])
        if (heading_delta > cfg.pixel_delta).mean() > cfg.title_frac:
            return False
        # Grayscale values close to the ink threshold fluctuate under H.264.
        # Only a confident dark stroke disappearing constitutes an erasure.
        erased = (old.ink & ~new.dilated & (a < cfg.ink_threshold - cfg.pixel_delta)
                  & ~old.annotations & ~new.annotations & ~old.controls & ~new.controls)
        erased=self._pointer_erasures(old,erased)
        erased_count = np.count_nonzero(erased)
        if erased_count > max(1, a.size * cfg.match_erased_fraction):
            return False
        retained = 1 - erased_count / max(1, old.ink_count)
        if retained < cfg.match_ink_retention:
            return False
        added = np.count_nonzero(new.ink & ~old.ink)
        # Tiny additions are handwriting too. The old .2% lower bound split
        # every short pen stroke into its own page.
        return 0 < added <= a.size * cfg.match_max_added_fraction

    def _candidates(self, new):
        n = len(self.pages)
        if not n:
            return []
        delta = self._coarse[:n] - new.coarse
        distance = np.abs(delta).mean(axis=2)
        # Containment catches builds with a large new diagram even when the
        # global hash/mean appearance has changed substantially.
        erased = np.maximum(-delta, 0).mean(axis=2)
        added = np.maximum(delta, 0).mean(axis=2)
        eligible = ((distance <= self.cfg.match_coarse_mad)
                    | (erased <= 1.5) | (added <= 1.5)).any(axis=1)
        order = np.flatnonzero(eligible)
        order = order[np.argsort(distance[order].min(axis=1), kind='stable')].tolist()
        if self._last in order:
            order.remove(self._last)
            order.insert(0, self._last)
        return order

    def _animated_build(self, old, new):
        """A numbered diagram can move locally while revealing another figure."""
        cfg=self.cfg
        a,b=old.ink_gray,new.ink_gray
        if old.body_count<a.size*cfg.match_min_body_ink or old.ink_count<a.size*cfg.minimum_ink_fraction:
            return False
        if min(float((a>cfg.bright_threshold).mean()),float((b>cfg.bright_threshold).mean()))<cfg.bright_min_fraction:
            return False
        hh=max(1,round(a.shape[0]*cfg.title_height))
        if (cv2.absdiff(a[:hh],b[:hh])>cfg.pixel_delta).mean()>cfg.title_frac:
            return False
        erased=(old.ink&~new.dilated&(a<cfg.ink_threshold-cfg.pixel_delta)
                &~old.annotations&~new.annotations&~old.controls&~new.controls)
        if erased.sum()>old.ink_count*.10:
            return False
        added=(new.ink&~old.dilated&~old.controls&~new.controls)
        if not max(old.ink_count*.15,a.size*.003)<=added.sum()<=a.size*cfg.match_max_added_fraction:
            return False
        _,_,parts,_=cv2.connectedComponentsWithStats(added.astype(np.uint8),8)
        # New text on a same-heading page is insufficient: the reveal must have
        # a connected figure substantially taller and larger than a text line.
        return bool(np.any((parts[1:,cv2.CC_STAT_HEIGHT]>a.shape[0]*.15)
                           &(parts[1:,cv2.CC_STAT_WIDTH]>a.shape[1]*.08)
                           &(parts[1:,cv2.CC_STAT_AREA]>a.size*.002)))

    def _local_variant(self, old, new):
        """A numbered page can animate/occlude a compact part of its canvas.

        Require substantial graphical replacement, unchanged heading and most
        original ink. Small text replacements retain the strict erasure check.
        """
        cfg = self.cfg
        a, b = old.gray, new.gray
        d = cv2.absdiff(a, b)
        hh = max(1, round(a.shape[0] * cfg.title_height))
        if (d[:hh] > cfg.pixel_delta).mean() > cfg.motion_context_frac:
            return False
        erased = old.ink & ~new.dilated & (old.ink_gray < cfg.ink_threshold - cfg.pixel_delta)
        reverse = new.ink & ~old.dilated & (new.ink_gray < cfg.ink_threshold - cfg.pixel_delta)
        old_lost, new_lost = int(erased.sum()), int(reverse.sum())
        if max(old_lost, new_lost) < a.size * .001:
            return False
        if max(old_lost / max(1, old.ink_count), new_lost / max(1, new.ink_count)) > .20:
            return False
        # Text can replace a small body region without changing the heading or
        # even the printed page number. Require a changed graphical component
        # taller than a text line before treating replacement as animation.
        significant=(erased|reverse).astype(np.uint8)
        _,_,changed,_=cv2.connectedComponentsWithStats(significant,8)
        if not np.any((changed[1:,cv2.CC_STAT_HEIGHT]>a.shape[0]*.10)
                      &(changed[1:,cv2.CC_STAT_AREA]>a.size*.0003)):
            return False
        mask = (d > cfg.pixel_delta).astype(np.uint8)
        # Discard isolated codec noise when measuring the affected rectangle.
        _, labels, parts, _ = cv2.connectedComponentsWithStats(mask, 8)
        meaningful = parts[:, cv2.CC_STAT_AREA] >= max(3, round(a.size / 57600 * 6))
        meaningful[0] = False
        ys, xs = np.nonzero(meaningful[labels])
        if not len(xs):
            return False
        area = (int(xs.max()) - int(xs.min()) + 1) * (int(ys.max()) - int(ys.min()) + 1)
        return area <= a.size * cfg.match_local_region_fraction

    def add(self, page):
        new = self._canvas(page['_thumb'])
        for i in self._candidates(new):
            self.comparisons += 1
            best, anchor = self.best[i], self.anchors[i]
            marker_match = markers_equal(best.marker, new.marker)
            if marker_match is False:
                continue
            if marker_match is None and number_changed(best.gray, new.gray, self.cfg):
                continue
            duplicate = self._same(best, new, marker_match)
            forward = not duplicate and self._build(best, new, marker_match is True)
            backward = not (duplicate or forward) and self._build(new, best, marker_match is True)
            reveal=False
            if marker_match and not(duplicate or forward or backward):
                forward=self._animated_build(best,new)
                backward=not forward and self._animated_build(new,best)
                reveal=forward or backward
            variant = bool(marker_match and not (duplicate or forward or backward)
                           and self._local_variant(best, new))
            if not (duplicate or forward or backward or variant):
                aligned = self._aligned(best, new, marker_match is True)
                if aligned is not new:
                    duplicate = self._same(best, aligned, marker_match)
                    forward = not duplicate and self._build(best, aligned, marker_match is True)
                    backward = not (duplicate or forward) and self._build(aligned, best, marker_match is True)
            anchored = False
            if not (duplicate or forward or backward or variant) and anchor is not best:
                anchored = self._build(anchor, new, marker_match is True)
                if not anchored:
                    anchored_new = self._aligned(anchor, new, marker_match is True)
                    if anchored_new is not new:
                        anchored = self._build(anchor, anchored_new, marker_match is True)
            if not (duplicate or forward or backward or anchored or variant):
                continue
            target = self.pages[i]
            reason=('same_frame' if duplicate else 'animated_reveal' if reveal else 'added_content' if forward else
                    'partial_revisit' if backward else 'anchor_annotation' if anchored else 'local_animation')
            self.events.append(dict(timestamp=page['timestamp'],first_seen=target['first_seen'],
                                    target=i,action='merge',reason=reason))
            first_seen = target['first_seen']
            observations = target.get('merged_observations', 1) + page.get('merged_observations', 1)
            # Never replace the completed page with a revisited partial build.
            replace = (forward or (anchored and new.ink_count >= best.ink_count * .98)
                       or (variant and new.ink_count > best.ink_count))
            if variant:
                self.variants += 1
            if replace:
                target.update(page)
                target.update(first_seen=first_seen, kind='build_final')
                self.best[i] = new
                self._coarse[i, 1] = new.coarse
                self.replaced += 1
            else:
                self.duplicates += 1
            target.update(merged_observations=observations, last_seen=page['end'])
            self._last = i
            return
        i = len(self.pages)
        if i == len(self._coarse):
            self._coarse = np.concatenate((self._coarse, np.empty_like(self._coarse)))
        self._coarse[i] = new.coarse
        self.pages.append(page)
        self.events.append(dict(timestamp=page['timestamp'],first_seen=page['first_seen'],
                                target=i,action='keep',reason='distinct_content'))
        self.anchors.append(new)
        self.best.append(new)
        self._last = i
