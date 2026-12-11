"""Minimal blpapi. Maybe something we integrat into a vam_blp_api wrapper/library.? Direct to blpapi is much better than xbbg"""

from __future__ import annotations

import time

import blpapi
import pandas as pd

_session: blpapi.Session | None = None
WAIT_MS = 5000     # one wait for the next event
QUIET_S = 120      # no event at all for this long while requests are open: give up


def session() -> blpapi.Session:
    global _session
    if _session is None:
        opts = blpapi.SessionOptions()
        opts.setServerHost("localhost")
        opts.setServerPort(8194)
        s = blpapi.Session(opts)
        if not s.start() or not s.openService("//blp/refdata"):
            raise RuntimeError("Could not connect to Bloomberg on localhost:8194")
        _session = s
    return _session


def _next_event(s, quiet_since: float, waiting_for: str):
    """Next event that carries messages. Raises if Bloomberg stays silent for QUIET_S or
    the session ends, so a pull cannot wait forever."""
    global _session
    while True:
        ev = s.nextEvent(WAIT_MS)
        et = ev.eventType()
        if et == blpapi.Event.TIMEOUT:
            if time.monotonic() - quiet_since > QUIET_S:
                raise TimeoutError(f"no answer from Bloomberg for {QUIET_S}s ({waiting_for})")
            continue
        if et == blpapi.Event.SESSION_STATUS:
            for m in ev:
                if m.messageType() == blpapi.Name("SessionTerminated"):
                    _session = None
                    raise RuntimeError(f"Bloomberg session terminated ({waiting_for})")
        return ev


def _collect(req) -> list:
    s = session()
    s.sendRequest(req)
    msgs = []
    start = time.monotonic()
    while True:
        ev = _next_event(s, start, "reference/history request")
        start = time.monotonic()
        for m in ev:
            if m.messageType() == blpapi.Name("RequestFailure"):
                raise RuntimeError(f"Bloomberg request failed: {m}")
            if m.messageType() in (blpapi.Name("ReferenceDataResponse"),
                                   blpapi.Name("HistoricalDataResponse")):
                msgs.append(m)
        if ev.eventType() == blpapi.Event.RESPONSE:
            return msgs


def _value(el):
    if el.isArray():
        rows = []
        for i in range(el.numValues()):
            row = el.getValueAsElement(i)
            rows.append({str(row.getElement(j).name()): _value(row.getElement(j))
                         for j in range(row.numElements())})
        return rows
    try:
        return el.getValue()
    except Exception:
        return None


def bdp(tickers: list[str], fields: list[str], overrides: dict | None = None) -> pd.DataFrame:
    svc = session().getService("//blp/refdata")
    req = svc.createRequest("ReferenceDataRequest")
    for t in tickers:
        req.append("securities", t)
    for f in fields:
        req.append("fields", f)
    for k, v in (overrides or {}).items():
        o = req.getElement("overrides").appendElement()
        o.setElement("fieldId", k)
        o.setElement("value", v)
    out = {}
    for m in _collect(req):
        if m.hasElement("responseError"):
            raise RuntimeError(f"Bloomberg responseError: {m.getElement('responseError')}")
        arr = m.getElement("securityData")
        for i in range(arr.numValues()):
            sd = arr.getValueAsElement(i)
            sec = sd.getElementAsString("security")
            if sd.hasElement("securityError"):
                print(f"  securityError for {sec}")
            fd = sd.getElement("fieldData")
            out[sec] = {f: (_value(fd.getElement(f)) if fd.hasElement(f) else None) for f in fields}
    return pd.DataFrame.from_dict(out, orient="index").reindex(tickers)


def _parse_hist(msg, fields) -> tuple[str, pd.DataFrame]:
    sd = msg.getElement("securityData")
    sec = sd.getElementAsString("security")
    fd = sd.getElement("fieldData")
    rows = []
    for i in range(fd.numValues()):
        e = fd.getValueAsElement(i)
        r = {"date": pd.Timestamp(e.getElementAsDatetime("date"))}
        for f in fields:
            if e.hasElement(f):
                r[f] = e.getElementAsFloat(f)
        rows.append(r)
    return sec, pd.DataFrame(rows)


def bdh_many(jobs: list[tuple[str, str, str]], fields: list[str],
             max_outstanding: int = 40, failed: dict | None = None) -> dict[str, pd.DataFrame]:
    """Concurrent single-security history requests: jobs = [(ticker, start, end)].

    Tickers that come back with an error or without any row are left out of the result;
    pass a dict as `failed` to get them with the reason.
    """
    s = session()
    svc = s.getService("//blp/refdata")
    out: dict[str, pd.DataFrame] = {}
    pending: dict[int, str] = {}
    queue = list(jobs)
    next_id = 1
    problems: dict[str, str] = {}
    last_event = time.monotonic()
    while queue or pending:
        while queue and len(pending) < max_outstanding:
            tk, start, end = queue.pop(0)
            req = svc.createRequest("HistoricalDataRequest")
            req.append("securities", tk)
            for f in fields:
                req.append("fields", f)
            req.set("startDate", start.replace("-", ""))
            req.set("endDate", end.replace("-", ""))
            cid = blpapi.CorrelationId(next_id)
            s.sendRequest(req, correlationId=cid)
            pending[next_id] = tk
            next_id += 1
        ev = _next_event(s, last_event, f"{len(pending)} history requests open")
        last_event = time.monotonic()
        if ev.eventType() == blpapi.Event.REQUEST_STATUS:
            for m in ev:
                if m.messageType() == blpapi.Name("RequestFailure"):
                    tk = pending.pop(m.correlationId().value(), None)
                    if tk:
                        problems[tk] = "request failed"
            continue
        if ev.eventType() not in (blpapi.Event.RESPONSE, blpapi.Event.PARTIAL_RESPONSE):
            continue
        for m in ev:
            cid = m.correlationId().value()
            if m.hasElement("responseError"):
                problems[pending.get(cid, "?")] = f"responseError {m.getElement('responseError')}"
            elif m.messageType() == blpapi.Name("HistoricalDataResponse") and m.hasElement("securityData"):
                if m.getElement("securityData").hasElement("securityError"):
                    problems[pending.get(cid, "?")] = "securityError"
                else:
                    sec, df = _parse_hist(m, fields)
                    if not df.empty:
                        out.setdefault(sec, []).append(df)
            if ev.eventType() == blpapi.Event.RESPONSE:
                pending.pop(cid, None)
    for tk, _, _ in jobs:
        if tk not in out:
            problems.setdefault(tk, "no data")
    for tk, why in problems.items():
        if tk not in out:
            print(f"  {tk}: {why}")
            if failed is not None:
                failed[tk] = why
    return {k: pd.concat(v).set_index("date") for k, v in out.items()}


def bdh(tickers: list[str], fields: list[str], start: str, end: str,
        **options) -> pd.DataFrame:
    
    svc = session().getService("//blp/refdata")
    req = svc.createRequest("HistoricalDataRequest")
    for t in tickers:
        req.append("securities", t)
    for f in fields:
        req.append("fields", f)
    req.set("startDate", start.replace("-", ""))
    req.set("endDate", end.replace("-", ""))
    req.set("periodicitySelection", "DAILY")
    for k, v in options.items():
        req.set(k, v)
    frames = {}
    for m in _collect(req):
        if m.hasElement("responseError"):
            raise RuntimeError(f"Bloomberg responseError: {m.getElement('responseError')}")
        sd = m.getElement("securityData")
        sec = sd.getElementAsString("security")
        if sd.hasElement("securityError"):
            print(f"  securityError for {sec}")
            continue
        fd = sd.getElement("fieldData")
        rows = []
        for i in range(fd.numValues()):
            e = fd.getValueAsElement(i)
            r = {"date": pd.Timestamp(e.getElementAsDatetime("date"))}
            for f in fields:
                if e.hasElement(f):
                    r[f] = e.getElementAsFloat(f)
            rows.append(r)
        df = pd.DataFrame(rows)
        if not df.empty:
            frames[sec] = df.set_index("date")
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, axis=1)
