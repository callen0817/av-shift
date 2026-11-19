"""Chunked libE57 extraction in an isolated process; poses applied per scan."""
import sys
from pathlib import Path
import numpy as np
import pye57
from pye57 import libe57
from av_common.data import allocate,atomic_json


def _color_limits(header):
    limits={}
    if header.node.isDefined('colorLimits'):
        node=header.node['colorLimits']
        for channel in ['Red','Green','Blue']:
            lo_key,hi_key=f'color{channel}Minimum',f'color{channel}Maximum'
            if node.isDefined(hi_key):
                lo=float(node[lo_key].value()) if node.isDefined(lo_key) else 0.0
                hi=float(node[hi_key].value())
                if np.isfinite(lo) and np.isfinite(hi) and hi>lo:
                    limits[channel]=(lo,hi)
    if len(limits)<3:
        try:
            proto=libe57.StructureNode(header.points.prototype())
            for channel in ['Red','Green','Blue']:
                if channel in limits: continue
                key='color'+channel
                if not proto.isDefined(key): continue
                field=proto[key]
                kind=field.type()
                if kind==libe57.E57_INTEGER:
                    typed=libe57.IntegerNode(field)
                    lo,hi=float(typed.minimum()),float(typed.maximum())
                elif kind==libe57.E57_SCALED_INTEGER:
                    typed=libe57.ScaledIntegerNode(field)
                    lo,hi=float(typed.scaledMinimum()),float(typed.scaledMaximum())
                elif kind==libe57.E57_FLOAT:
                    typed=libe57.FloatNode(field)
                    lo,hi=float(typed.minimum()),float(typed.maximum())
                else:
                    continue
                if np.isfinite(lo) and np.isfinite(hi) and hi>lo and hi<=65535.0:
                    limits[channel]=(lo,hi)
        except Exception:
            pass
    return limits


def _normalize_color_channel(values,bounds):
    arr=np.asarray(values,dtype='float64')
    if bounds is not None:
        lo,hi=bounds
        return np.clip((arr-lo)/(hi-lo),0.0,1.0)
    if arr.size==0:
        return arr
    peak=float(np.nanmax(arr))
    if peak<=1.0:
        scale=1.0
    elif peak<=255.0:
        scale=255.0
    else:
        scale=65535.0
    return np.clip(arr/scale,0.0,1.0)


def _make_scan_buffers(reader,fields,capacity=200_000):
    data={}
    buffers=libe57.VectorSourceDestBuffer()
    for field in fields:
        if field in {'colorRed','colorGreen','colorBlue'}:
            arr=np.empty(capacity,dtype='float64')
            buf=libe57.SourceDestBuffer(reader.image_file,field,arr,capacity,True,True)
        else:
            arr,buf=reader.make_buffer(field,capacity)
        data[field]=arr
        buffers.append(buf)
    return data,buffers


def extract(path,folder):
    folder=Path(folder)
    with pye57.E57(path) as reader:
        headers=[reader.get_header(i) for i in range(reader.scan_count)]
        count=sum(header.point_count for header in headers)
        if not count: raise ValueError('E57 contains no points.')
        scan_has_color=[all('color'+channel in set(header.point_fields) for channel in ['Red','Green','Blue']) for header in headers]
        xyz=allocate(folder,'points',(count,3))
        rgb=allocate(folder,'colors',(count,3),'float32') if any(scan_has_color) else None
        intensity=allocate(folder,'attr_intensity',(count,),'float64')
        offset=0; scans=[]; any_colors=False; all_colors=True
        for index,header in enumerate(headers):
            names=set(header.point_fields)
            cartesian=all('cartesian'+axis in names for axis in 'XYZ')
            coordinates=['cartesian'+axis for axis in 'XYZ'] if cartesian else ['sphericalRange','sphericalAzimuth','sphericalElevation']
            if not all(field in names for field in coordinates): raise ValueError('Unsupported E57 coordinates.')
            invalid='cartesianInvalidState' if cartesian else 'sphericalInvalidState'
            color=scan_has_color[index]
            limits=_color_limits(header) if color else {}
            fields=coordinates+[key for key in ['colorRed','colorGreen','colorBlue','intensity',invalid] if key in names]
            data,buffers=_make_scan_buffers(reader,fields,200_000)
            stream=header.points.reader(buffers); start=offset
            try:
                while True:
                    n=stream.read()
                    if not n: break
                    positions=np.column_stack([data[key][:n] for key in coordinates])
                    if not cartesian:
                        from pye57.e57 import convert_spherical_to_cartesian
                        positions=convert_spherical_to_cartesian(positions)
                    valid=np.isfinite(positions).all(axis=1)
                    if invalid in data: valid &= data[invalid][:n]==0
                    positions=positions[valid]
                    if header.has_pose(): positions=reader.to_global(positions,header.rotation,header.translation)
                    end=offset+len(positions); xyz[offset:end]=positions
                    if rgb is not None:
                        if color:
                            rgb[offset:end]=np.column_stack([_normalize_color_channel(data['color'+channel][:n][valid],limits.get(channel)) for channel in ['Red','Green','Blue']])
                            any_colors=True
                        else: rgb[offset:end]=.5
                    intensity[offset:end]=data['intensity'][:n][valid] if 'intensity' in data else np.nan
                    offset=end
            finally: stream.close()
            all_colors &= color
            scans.append({'has_colors':color,'index':index,'start':start,'stop':offset,'rotation_wxyz':header.rotation.tolist(),'translation':header.translation.tolist()})
        if not offset: raise ValueError('E57 contains no valid finite points.')
        xyz.flush(); intensity.flush()
        if rgb is not None: rgb.flush()
        crs=reader.root['coordinateMetadata'].value() if reader.root.isDefined('coordinateMetadata') else None
        atomic_json(folder/'e57.json',{'format':'E57','count':offset,'raw_count':count,'has_colors':any_colors,'colors_complete':all_colors,'scans':scans,'crs':crs,'units':'metres'})


def main(args=None):
    args=sys.argv[1:] if args is None else args
    extract(args[0],args[1])

if __name__=='__main__': main()
