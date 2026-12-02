"""Required macOS process-start evidence, normalized without floating timestamps.

The installed proc_info.h ABI provides epoch seconds and microseconds. PID plus
those fields identifies a process across repeated observations and PID reuse.
No locale-dependent ps parsing, inferred old starts or precision allowance.
"""
import ctypes
from datetime import datetime,timedelta,timezone
import os
import sys

SOURCE='darwin.proc_pidinfo.PROC_PIDTBSDINFO'
FORMAT='sec-os-process-start-v1'
EPOCH=datetime(1970,1,1,tzinfo=timezone.utc)


class _ProcBSDInfo(ctypes.Structure):
    # macOS SDK sys/proc_info.h; uid_t/gid_t/uint32_t are 32-bit; MAXCOMLEN=16.
    _fields_=[(name,ctypes.c_uint32) for name in (
        'pbi_flags','pbi_status','pbi_xstatus','pbi_pid','pbi_ppid','pbi_uid',
        'pbi_gid','pbi_ruid','pbi_rgid','pbi_svuid','pbi_svgid','rfu_1')]+[
        ('pbi_comm',ctypes.c_char*16),('pbi_name',ctypes.c_char*32),
        *[(name,ctypes.c_uint32) for name in ('pbi_nfiles','pbi_pgid','pbi_pjobc','e_tdev','e_tpgid')],
        ('pbi_nice',ctypes.c_int32),('pbi_start_tvsec',ctypes.c_uint64),('pbi_start_tvusec',ctypes.c_uint64)]


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def utc_time(value):
    if not isinstance(value,str):raise ValueError('required UTC timestamp missing')
    try:parsed=datetime.fromisoformat(value)
    except ValueError as error:raise ValueError('invalid required UTC timestamp') from error
    if parsed.tzinfo is None or parsed.utcoffset()!=timedelta(0):raise ValueError('required timestamp must be UTC')
    return parsed


def process_key(record,*,at=None):
    """Validate successful normalized OS evidence and return stable PID/start."""
    if not isinstance(record,dict) or (record.get('format'),record.get('source'),record.get('status'))!=(FORMAT,SOURCE,'passed'):
        raise ValueError('required successful OS process-start evidence missing')
    pid=record.get('process_id');seconds=record.get('start_unix_seconds');microseconds=record.get('start_microseconds')
    if type(pid) is not int or pid<=0 or type(seconds) is not int or seconds<0 or type(microseconds) is not int or not 0<=microseconds<1000000:
        raise ValueError('invalid OS process identity fields')
    try:start=EPOCH+timedelta(seconds=seconds,microseconds=microseconds)
    except OverflowError as error:raise ValueError('OS process start outside UTC range') from error
    if record.get('started_utc')!=start.isoformat():raise ValueError('OS process start normalization differs')
    observed=utc_time(record.get('observed_utc'))
    if start>observed:raise ValueError('OS process start is in the future')
    if at is not None and observed>utc_time(at):raise ValueError('OS start observation follows invocation/session boundary')
    return pid,seconds,microseconds


def observe_process():
    """Query this actual process; unavailable required evidence stays unavailable."""
    pid=os.getpid()
    try:
        if sys.platform!='darwin':raise OSError('required proc_pidinfo start evidence is available only on pinned macOS')
        if ctypes.sizeof(_ProcBSDInfo)!=136:raise OSError('unexpected installed proc_bsdinfo ABI size')
        library=ctypes.CDLL('/usr/lib/libproc.dylib',use_errno=True)
        query=library.proc_pidinfo
        query.argtypes=[ctypes.c_int,ctypes.c_int,ctypes.c_uint64,ctypes.c_void_p,ctypes.c_int]
        query.restype=ctypes.c_int
        info=_ProcBSDInfo();ctypes.set_errno(0)
        count=query(pid,3,0,ctypes.byref(info),ctypes.sizeof(info))
        if count!=ctypes.sizeof(info):raise OSError(ctypes.get_errno(),f'proc_pidinfo returned {count}; expected {ctypes.sizeof(info)}')
        if info.pbi_pid!=pid:raise OSError('proc_pidinfo returned another PID')
        seconds=int(info.pbi_start_tvsec);microseconds=int(info.pbi_start_tvusec)
        if not 0<=microseconds<1000000:raise OSError('proc_pidinfo returned invalid microseconds')
        start=EPOCH+timedelta(seconds=seconds,microseconds=microseconds)
        record={'format':FORMAT,'source':SOURCE,'status':'passed','process_id':pid,
            'start_unix_seconds':seconds,'start_microseconds':microseconds,
            'started_utc':start.isoformat(),'observed_utc':utc_now()}
        process_key(record)
        return record
    except (OSError,ValueError,OverflowError) as error:
        return {'format':FORMAT,'source':SOURCE,'status':'unavailable','process_id':pid,
            'observed_utc':utc_now(),'reason':str(error)}
