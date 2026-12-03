"""Build fixed numeric and sky receiver plates from all twelve measured poses."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.optimize import linprog

from clock_cubies import SEGMENTS
from twelve_hours import HOURS


def numeric_plate(actual,indices,counts,slots=None,cutoff=.565,exclusive=False):
    truth=np.array([[c in SEGMENTS[int(d)] for d in f"{h:02d}" for c in "abcdefg"]
                    for h in HOURS])
    pixels=actual.reshape(12,-1)
    weights=np.zeros(pixels.shape[1],dtype=np.float32)
    multiplicity = np.bincount(indices, minlength=len(weights)) if exclusive else None
    readings=[]
    for k,window in enumerate(np.split(indices,np.cumsum(counts)[:-1])):
        if multiplicity is not None:
            # Adjacent strokes touch at their beveled ends. A shared ray cannot
            # hold two independently fitted transmissions on one physical plate.
            window = window[multiplicity[window] == 1]
        enter=pixels[:,window]
        expected=truth[:,k]
        measured=enter.mean(axis=1)
        coefficients=np.ones(len(window))
        needs_calibration=np.any(expected&(measured<cutoff+.095)) or np.any(~expected&(measured>=cutoff-.015))
        if needs_calibration and (slots is None or k in slots):
            patterns,group,sizes=np.unique(enter.T,axis=0,return_inverse=True,return_counts=True)
            sense=np.where(expected,-1.,1.)
            # The last variable is the separation margin around a common cutoff.
            fit=linprog(np.r_[np.zeros(len(sizes)),-1],
                        A_ub=np.c_[patterns.T*sense[:,None],np.ones(12)],b_ub=(cutoff+.025)*sense,
                        A_eq=np.r_[np.ones(len(sizes)),0.][None,:],b_eq=[1.],
                        bounds=[*(zip(np.zeros(len(sizes)),np.minimum(1.,sizes/max(4,.12*len(window))))),
                                (None,None)],method="highs")
            if not fit.success:
                raise RuntimeError(f"Could not calibrate window {k}: {fit.message}")
            coefficients=(fit.x[:-1]/sizes)[group]
        weights[window]=coefficients
        readings.append(np.average(enter,axis=1,weights=coefficients))
    levels=np.asarray(readings).T
    if not np.array_equal(levels>cutoff,truth):
        raise RuntimeError("The fixed plate did not separate all 168 stroke checks.")
    return weights.reshape(actual.shape[1:]),levels


def sky_plate(sky,goal):
    actual_goal=(sky&goal).sum(axis=0)
    leaked=(sky&~goal).sum(axis=0)
    field=goal.any(axis=0)
    weight=np.where(actual_goal>0,(actual_goal+.55)/(actual_goal+.55+.53*leaked),.025)
    weight=ndimage.gaussian_filter(weight.astype(np.float32),.74,truncate=2.)*field
    solar=ndimage.gaussian_filter(goal[:7].any(axis=0).astype(np.float32),2.)
    lunar=ndimage.gaussian_filter(goal[7:].any(axis=0).astype(np.float32),2.)
    return weight,solar/np.maximum(solar+lunar,1.e-5)


def contour_plate(sky,goal,sun_retention=.93):
    """Choose one transmission mask that retains the outlines at all twelve poses."""
    field=goal.any(axis=0)
    seen=sky[:,field]
    target=goal[:,field]
    good=seen&target
    leaked=seen&~target
    pattern=np.column_stack((good.T,leaked.T))
    signatures,inverse,sizes=np.unique(pattern,axis=0,return_inverse=True,return_counts=True)
    count=len(sky)
    useful,ghost=(part.T.astype(float)*sizes for part in np.split(signatures,[count],axis=1))
    required=useful.sum(axis=1)
    # Keep at least 93% of the available outline at each hold, even the smaller crescent.
    baseline=np.maximum(required,1.)
    cost=(ghost/baseline[:,None]).sum(axis=0)-.07*(useful/baseline[:,None]).sum(axis=0)
    retention=np.full(count,.93)
    retention[1:6]=sun_retention
    result=linprog(cost,A_ub=-useful,b_ub=-retention*required,bounds=(0.,1.),method="highs")
    if not result.success:
        raise RuntimeError(f"Could not fit the fixed contour plate: {result.message}")
    plate=np.zeros(field.shape,dtype=np.float32)
    plate[field]=result.x[inverse]
    return ndimage.gaussian_filter(plate,.65,truncate=2.)*field


def match_sky_plate(sky, goal, reference):
    """Fit one fixed plate to the original receiver intensity across every pose."""
    calibration, plate, study = reference
    with np.load(calibration) as source, np.load(plate) as filter_file:
        reference_rays = source["sky_transmitted"]
        reference_weights = filter_file["sky_weights"]
        if not np.array_equal(goal, source["sky_expected"]):
            raise ValueError("The reference and the new cube must share the same sky targets")
    parameters = json.loads(study.read_bytes())
    profile = parameters.get("sky_profile", {})
    light_step = round((sky.shape[-1]-1)/(1.72*parameters["n"]))
    blur = profile.get("screen_blur", .23)*light_step
    cutoff = profile.get("screen_cutoff", .75)

    def incident(transmitted):
        shadow = ndimage.gaussian_filter((~transmitted).astype(np.float32),
                                         (0., blur, blur), truncate=2.5)
        return 1.-np.clip(shadow/cutoff, 0., 1.)

    target = incident(reference_rays)*reference_weights
    actual = incident(sky)
    importance = np.where(target > .31, 1., 4.)
    numerator = (importance*actual*target).sum(axis=0)
    denominator = (importance*actual**2).sum(axis=0)
    return np.clip(numerator/np.maximum(denominator, 1.e-5), 0., 1.)*goal.any(axis=0)


def retune_windows(data, base_weights, slots, cutoff):
    """Change the specified number windows while leaving the rest of the plate fixed."""
    rays, indices, counts = (data[key] for key in ("transmitted","indices","counts"))
    fitted,_ = numeric_plate(rays,indices,counts,cutoff=cutoff,exclusive=True)
    weights = base_weights.copy()
    windows = np.split(indices,np.cumsum(counts)[:-1])
    unique = np.bincount(indices,minlength=weights.size) == 1
    for k in slots:
        edit = windows[k][unique[windows[k]]]
        weights.ravel()[edit] = fitted.ravel()[edit]
    flat_rays = rays.reshape(len(HOURS),-1)
    levels = np.column_stack([np.average(flat_rays[:, window],axis=1,weights=weights.ravel()[window])
                              for window in windows])
    truth = np.array([[c in SEGMENTS[int(d)] for d in f"{h:02d}" for c in "abcdefg"] for h in HOURS])
    if not np.array_equal(levels > cutoff, truth):
        raise RuntimeError("The retuned plate did not separate all 168 stroke checks.")
    return weights, levels


def make(source,dest,contour=False,slots=None,sun_retention=.93,cutoff=.565,reference=None,preserve=None):
    with np.load(source) as data:
        if preserve:
            with np.load(preserve) as original:
                payload = {key: original[key] for key in original.files}
            weights,measured=retune_windows(data,payload["weights"],slots,cutoff)
        else:
            sky,goal=data["sky_transmitted"],data["sky_expected"]
            sky_weights,sky_warmth=sky_plate(sky,goal)
            weights,measured=numeric_plate(data["transmitted"],data["indices"],data["counts"],
                                           slots,cutoff,exclusive=bool(reference))
            if reference:
                sky_weights=match_sky_plate(sky,goal,reference)
            elif contour:
                sky_weights=contour_plate(sky,goal,sun_retention)
            payload = dict(sky_weights=sky_weights,sky_warmth=sky_warmth)
    payload.update(weights=weights,measured_segments=measured)
    np.savez_compressed(dest,**payload)
    print("Fixed plates calibrated; 04 lower-left flux",round(float(measured[-1,11]),3),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("calibration",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--contour",action="store_true")
    parser.add_argument("--numeric-slot",type=int,nargs="*")
    parser.add_argument("--sun-retention",type=float,default=.93)
    parser.add_argument("--cutoff",type=float,default=.565)
    parser.add_argument("--reference",type=Path,nargs=3,metavar=("CALIBRATION","PLATE","STUDY"))
    parser.add_argument("--preserve-plate",type=Path,help="Keep the existing plate except for the listed numeric slots")
    args=parser.parse_args()
    if args.preserve_plate and (not args.numeric_slot or args.reference or args.contour):
        parser.error("--preserve-plate needs numeric slots and cannot be used with --reference or --contour")
    if any(slot not in range(14) for slot in args.numeric_slot or ()):
        parser.error("Numeric slots run from 0 to 13")
    make(args.calibration,args.output,args.contour,args.numeric_slot,args.sun_retention,
         args.cutoff,args.reference,args.preserve_plate)
