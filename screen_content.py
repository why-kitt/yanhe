"""Deterministic CPU geometry/classification; no OCR/model/network dependency."""
import cv2
import numpy as np

OTHER_DIR = '其他画面'


class AnalysisFrame(np.ndarray):
    """Small canvas with an independently decoded, sharper footer strip.

    Numpy copies retain the strip; OpenCV still receives an ordinary image.
    The strip never changes the displayed canvas or the exported source frame.
    """
    def __new__(cls, gray, footer=None, annotations=None):
        value=np.asarray(gray).view(cls)
        value.footer=footer
        value.annotations=annotations
        return value

    def __array_finalize__(self, source):
        self.footer=getattr(source,'footer',None)
        self.annotations=getattr(source,'annotations',None)
        self._marker_cache=getattr(source,'_marker_cache',None)


def page_marker(gray,cfg):
    detail=getattr(gray,'footer',None)
    cached=getattr(gray,'_marker_cache',None)
    if detail is not None and cached is not None and cached[0]==cfg.ink_threshold:
        return cached[1]
    result=_page_marker(gray,cfg)
    if detail is not None:
        gray._marker_cache=(cfg.ink_threshold,result)
    return result


def _page_marker(gray,cfg):
    """A compact footer mark, normalized independently of capture jitter.

    Keep this separate from the surrounding diagram: annotations can extend
    into the footer without changing the page number itself.
    """
    h,w=gray.shape
    detail=getattr(gray,'footer',None)
    if detail is not None:
        # FFmpeg crops the original rightmost 16%, bottommost 8% before
        # scaling. A 3-digit number is no longer only a few thumbnail pixels.
        roi=np.asarray(detail)
        x0,y0=w*.84,h*.92
        sx,sy=w*.16/roi.shape[1],h*.08/roi.shape[0]
        left=round((w*.90-x0)/sx)
        top=0
        roi=roi[top:,left:]
        x0+=left*sx;y0+=top*sy
    else:
        y0,x0=int(h*.89),int(w*.90)
        roi=np.asarray(gray[y0:,x0:])
        sx=sy=1
    # Select the lowest text line, so a teacher's stroke higher in the footer
    # cannot change the identity or bounding box of an existing page number.
    mask=(roi<(max(cfg.ink_threshold,220) if detail is not None else cfg.ink_threshold)).astype(np.uint8)
    count,labels,parts,_=cv2.connectedComponentsWithStats(mask,8)
    valid=[i for i in range(1,count) if parts[i,cv2.CC_STAT_AREA]>=max(1,1/(sx*sy))
           and parts[i,cv2.CC_STAT_LEFT]>0
           and parts[i,cv2.CC_STAT_LEFT]+parts[i,cv2.CC_STAT_WIDTH]<roi.shape[1]
           and parts[i,cv2.CC_STAT_HEIGHT]*sy<=h*.06
           and parts[i,cv2.CC_STAT_WIDTH]*sx<=w*.10
           and parts[i,cv2.CC_STAT_TOP]+parts[i,cv2.CC_STAT_HEIGHT]<roi.shape[0]]
    if not valid:return None
    baseline=max(parts[i,cv2.CC_STAT_TOP]+parts[i,cv2.CC_STAT_HEIGHT] for i in valid)
    selected=[i for i in valid if abs(parts[i,cv2.CC_STAT_TOP]+parts[i,cv2.CC_STAT_HEIGHT]-baseline)*sy<=max(1,h*.008)]
    ys,xs=np.nonzero(np.isin(labels,selected))
    if not len(xs):return None
    box=(int(xs.min()),int(ys.min()),int(xs.max()+1),int(ys.max()+1))
    x,y,r,b=box
    if (b-y)*sy>h*.06 or (r-x)*sx>w*.10:return None
    patch=(255-roi[y:b,x:r]).astype(np.float32)
    signature=cv2.resize(patch,(32,16),interpolation=cv2.INTER_AREA).ravel()
    norm=float(np.linalg.norm(signature))
    if norm==0:return None
    return (signature/norm,
            (int(x*sx+x0),int(y*sy+y0),int(np.ceil(r*sx+x0)),int(np.ceil(b*sy+y0))),
            (patch,box,roi.shape,(255-roi).astype(np.float32),gray.shape))


def markers_equal(a,b):
    if a is None or b is None:return None
    if float(np.dot(a[0],b[0]))>=.97:
        return True
    if len(a)>2 and len(b)>2 and a[2][2]==b[2][2]:
        # One codec-fringe pixel can expand a number's bounding box and make
        # its resized signature disagree. Compare in the shared footer grid as
        # well; different digits must still meet the same strict similarity.
        pa,(ax,ay,ar,ab)=a[2][:2]
        pb,(bx,by,br,bb)=b[2][:2]
        x,y,r,bottom=min(ax,bx),min(ay,by),max(ar,br),max(ab,bb)
        aa=np.zeros((bottom-y,r-x),np.float32);ba=np.zeros_like(aa)
        aa[ay-y:ab-y,ax-x:ar-x]=pa
        ba[by-y:bb-y,bx-x:br-x]=pb
        norm=float(np.linalg.norm(aa)*np.linalg.norm(ba))
        if norm and float(np.sum(aa*ba))/norm>=.97:
            return True
        width_a,width_b=ar-ax,br-bx
        if min(width_a,width_b)<max(width_a,width_b)*.8:
            return False
        for source,target in ((a,b),(b,a)):
            patch,(x,y,r,bottom),_,_,shape=source[2]
            if source[1][0]<shape[1]*.94 or source[1][2]-source[1][0]>shape[1]*.065:
                continue
            observed=target[2][3][y:bottom,x:r]
            norm=float(np.linalg.norm(patch)*np.linalg.norm(observed))
            if norm and float(np.sum(patch*observed))/norm>=.97:
                return True
    return False


def presentation_controls(gray):
    """Locate repeated compact presentation buttons on otherwise white edges.

    Detect the button layout before excluding any pixels. Merely being near an
    edge does not make text, a diagram or a page number disposable.
    """
    a=np.asarray(gray)
    h,w=a.shape
    result=np.zeros(a.shape,dtype=bool)
    edge=max(8,round(w*.04))
    regions=[(0,round(h*.22),edge,round(h*.91),False),
             (w-edge,round(h*.22),w,round(h*.91),False),
             (0,round(h*.94),round(w*.18),h,True)]
    for x0,y0,x1,y1,horizontal in regions:
        roi=a[y0:y1,x0:x1]
        if (roi>245).mean()<.70:
            continue
        mask=(roi<245).astype(np.uint8)
        joined=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
        count,labels,parts,centers=cv2.connectedComponentsWithStats(joined,8)
        buttons=[]
        for i in range(1,count):
            x,y,bw,bh,area=parts[i]
            if (bw<2 or bh<2 or bw>w*.035 or bh>h*.065 or area<4
                    or not .4<=bw/bh<=2.5):
                continue
            patch=roi[y:y+bh,x:x+bw]
            if patch.mean()<180 or np.mean(patch>245)<.25:
                continue
            buttons.append(i)
        if len(buttons)<4:
            continue
        direction=0 if horizontal else 1
        ordered=sorted(buttons,key=lambda i:centers[i,direction])
        along=np.array([centers[i,direction] for i in ordered])
        across=np.array([centers[i,1-direction] for i in ordered])
        step=np.diff(along)
        limit=w*.04 if horizontal else h*.09
        if np.ptp(across)>max(3,w*.01) or np.count_nonzero((step>=3)&(step<=limit))<3:
            continue
        boxes=parts[ordered]
        left,top=boxes[:,:2].min(axis=0)
        right,bottom=(boxes[:,:2]+boxes[:,2:4]).max(axis=0)
        # The active pen button can be solid black while the other buttons are
        # pale outlines. Once the repeated layout is established, include that
        # button and the spaces between buttons in the same narrow toolbar.
        result[max(y0,top+y0-1):min(y1,bottom+y0+1),
               max(x0,left+x0-1):min(x1,right+x0+1)]=True
    return result


def content_box(gray,cfg):
    # Crop only flat black borders. A dark slide with bright text must keep
    # its canvas geometry even when the text occupies a narrow central area.
    if (gray<32).mean()>.5 and (gray>cfg.class_bright_level).mean()<.30:
        return 0,0,gray.shape[1],gray.shape[0]
    active=gray>min(8,cfg.border_black)
    def bounds(axis):
        positions=np.flatnonzero(active.any(axis=axis))
        if not len(positions):return 0,gray.shape[1-axis]
        return int(positions[0]),int(positions[-1]+1)
    y0,y1=bounds(1);x0,x1=bounds(0)
    return x0,y0,x1,y1


def content_pair(a,b,cfg):
    xa,ya,wa,ha=content_box(a,cfg);xb,yb,wb,hb=content_box(b,cfg)
    aa=a[ya:ha,xa:wa];bb=b[yb:hb,xb:wb]
    if bb.shape!=aa.shape:bb=cv2.resize(bb,(aa.shape[1],aa.shape[0]),interpolation=cv2.INTER_AREA)
    return aa,bb


def footer_mask(shape,cfg):
    h,w=shape;mask=np.zeros(shape,np.uint8)
    mask[int(h*cfg.footer_top):,int(w*cfg.footer_right):]=1
    return mask.astype(bool)


def clean_delta(a,b,cfg):
    """Work in slide-content coordinates; number-region pixels are never removed."""
    if np.array_equal(a,b):return np.zeros_like(a),False
    a,b=content_pair(a,b,cfg)
    d=cv2.absdiff(a,b);mask=(d>cfg.pixel_delta).astype(np.uint8)
    protected=footer_mask(a.shape,cfg)
    if not mask.any():return d*0,False
    if (mask.astype(bool)&protected).any():return np.where(mask,d,0),True
    n,labels,parts,_=cv2.connectedComponentsWithStats(mask,8)
    scale=a.shape[1]/320
    # A paragraph of small glyphs is not a cursor. Only a sparse pair of compact
    # components can be an old/new pointer. LUT indexing avoids O(Ncomponents*Npixels).
    if n-1<=cfg.cursor_max_components:
        keep=(parts[:,cv2.CC_STAT_AREA]>cfg.cursor_component_pixels*scale*scale)
        keep|=(parts[:,cv2.CC_STAT_WIDTH]>cfg.cursor_component_extent*scale)
        keep|=(parts[:,cv2.CC_STAT_HEIGHT]>cfg.cursor_component_extent*scale)
        for i in range(1,n):
            if keep[i]:
                continue
            x,y,w,h,_=parts[i]
            margin=max(2,round(3*scale))
            box=(slice(max(0,y-margin),y+h+margin),slice(max(0,x-margin),x+w+margin))
            # Replacing a small letter/operator is not a moving pointer. Keep
            # changes with ink in both text neighborhoods, even at the edge.
            if min(np.count_nonzero(a[box]<cfg.ink_threshold),
                   np.count_nonzero(b[box]<cfg.ink_threshold))>2*scale*scale:
                keep[i]=True
        keep[0]=False;mask=keep[labels]
    return np.where(mask,d,0),False


def number_changed(a,b,cfg):
    marker_match=markers_equal(page_marker(a,cfg),page_marker(b,cfg))
    if marker_match is not None:return not marker_match
    # A photo, diagram or handwritten stroke in the broad footer region is not
    # evidence of a changed page number when no compact number is readable.
    return False


def classify(gray,cfg,kind='stable'):
    x0,y0,x1,y1=content_box(gray,cfg);a=gray[y0:y1,x0:x1]
    h,w=a.shape;aspect=w/max(1,h)
    bright=float((a>cfg.class_bright_level).mean())
    # Window chrome: several broad horizontal separators near the top. A normal
    # slide title/rule is not enough to trigger this veto.
    upper=a[:max(2,int(h*cfg.class_chrome_height))].astype(np.int16)
    broad=(np.abs(np.diff(upper,axis=0))>cfg.class_chrome_delta).mean(axis=1)
    rows=np.flatnonzero(broad>cfg.class_chrome_width)
    groups=1+int(np.count_nonzero(np.diff(rows)>1)) if len(rows) else 0
    bottom=a[int(h*(1-cfg.class_taskbar_height)):]
    taskbar=float((bottom<cfg.class_taskbar_level).mean())
    # A photograph occupying the bottom of a slide is not a taskbar. Require
    # a full-width boundary followed by a flat strip at the screen's edge.
    edge_rows=np.abs(np.diff(a.astype(np.int16),axis=0))
    taskbar_boundary=False
    for row in range(max(0,int(h*.92)),h-2):
        strip=a[row+1:]
        if strip.shape[0]<max(4,round(h*cfg.class_taskbar_min_height)):
            continue
        # A box around a teaching diagram has the same paper colour on both
        # sides of its bottom rule. A taskbar replaces the screen background.
        before=a[max(0,row-3):row]
        if abs(float(np.median(before))-float(np.median(strip)))<cfg.class_chrome_delta:
            continue
        left_icons=np.count_nonzero(strip[:,:max(1,w//4)]<cfg.ink_threshold)
        right_icons=np.count_nonzero(strip[:,int(w*.85):]<cfg.ink_threshold)
        if ((edge_rows[row]>cfg.class_chrome_delta).mean()>.80 and strip[-2:].std()<12
                and left_icons>=3*(w/320)**2 and right_icons>=3*(w/320)**2):
            taskbar_boundary=True
            break
    features=dict(box=[x0,y0,x1,y1],aspect=aspect,bright_fraction=bright,chrome_bands=groups,taskbar_dark_fraction=taskbar)
    if kind=='video':return 'other','video_representative',features
    if bright>.99:
        # Narrow static edge labels can remain during an otherwise empty build.
        # Keep all central and bottom-left content; ignore only page furniture.
        margin=max(1,round(w*cfg.class_blank_margin))
        central=np.zeros(a.shape,dtype=bool)
        central[:,margin:w-margin]=True
        visible=a[central & ~footer_mask(a.shape,cfg)]
        if visible.std()<1 and visible.min()>=225:
            return 'other','blank_transition',features
    if not cfg.class_aspect_min<=aspect<=cfg.class_aspect_max:return 'other','window_geometry',features
    if bright<cfg.class_bright_fraction:
        # Dark teaching figures and photo slides are valid pages too. Flat
        # blank/no-signal screens lack the contrast and structure of such pages.
        edges=float((cv2.Canny(a,60,150)>0).mean())
        features.update(edge_fraction=edges,contrast=float(a.std()))
        if bright<.008 or edges<.015 or a.std()<25:
            return 'other','non_slide_background',features
    if groups>=cfg.class_chrome_bands:return 'other','window_chrome',features
    if taskbar_boundary:return 'other','taskbar_or_window_overlay',features
    return 'slide','dark_slide_canvas' if bright<cfg.class_bright_fraction else 'slide_canvas',features


def context_equal(a,b,cfg):
    """Local animation must retain BOTH its heading and protected page number."""
    marker_match=markers_equal(page_marker(a,cfg),page_marker(b,cfg))
    if marker_match is False:return False
    if np.array_equal(a,b):return True
    a,b=content_pair(a,b,cfg)
    footer=footer_mask(a.shape,cfg)
    # Without an observed number-region marker, retain the older broad context
    # check: identical chapter headings alone must not merge different slides.
    marker_count=int(((a<cfg.ink_threshold)&footer).sum())
    has_number=marker_match is True or 0<marker_count<=cfg.number_marker_pixels*(a.shape[1]/320)**2
    if has_number:
        if marker_match is None and np.any(cv2.absdiff(a,b)[footer]>cfg.pixel_delta):return False
    fraction=cfg.context_title_height if has_number else cfg.motion_context_height
    hh=max(1,round(a.shape[0]*fraction))
    d=cv2.absdiff(a[:hh],b[:hh])
    if d.mean()>cfg.stable_mad or (d>cfg.pixel_delta).mean()>cfg.motion_context_frac:return False
    # Limit fallback grouping to localized changes, not wholesale page edits.
    d=cv2.absdiff(a,b)
    return float((d>cfg.pixel_delta).mean())<=cfg.context_change_fraction


def heading_equal(a,b,cfg):
    a,b=content_pair(a,b,cfg);hh=max(1,round(a.shape[0]*cfg.context_title_height))
    d=cv2.absdiff(a[:hh],b[:hh])
    return d.mean()<=cfg.stable_mad and (d>cfg.pixel_delta).mean()<=cfg.motion_context_frac
