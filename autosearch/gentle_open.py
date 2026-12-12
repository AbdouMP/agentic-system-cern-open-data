"""Open a remote ROOT file with uproot's fsspec source on ONE aiohttp session limited to a few kept-alive connections
(uproot's HTTPSource opened a new connection per byte range, about 40 per file, and got us rate-limited by the server)."""
import aiohttp, uproot
NCONN = 4
async def _client(**kw):
    return aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=NCONN, limit_per_host=NCONN), timeout=aiohttp.ClientTimeout(total=240, sock_read=90), **kw)
def gopen(url):
    return uproot.open(url, handler=uproot.source.fsspec.FSSpecSource, get_client=_client, cache_type="none")


# XRootD route (10 December): the same files on the same CERN storage, through root://eospublic.cern.ch, the access method the
# portal lists for bulk reading; it is not subject to the web server's request limit. Chosen with the environment variable ALP_XROOTD=1.
import os
_https_gopen = gopen
def gopen(url):
    if os.environ.get("ALP_XROOTD") == "1" and url.startswith("https://opendata.cern.ch/eos/"):
        return uproot.open(url.replace("https://opendata.cern.ch/eos/", "root://eospublic.cern.ch//eos/"), timeout=int(os.environ.get("ALP_XROOTD_TIMEOUT", "120")), handler=uproot.source.xrootd.XRootDSource)   # the native source splits large vector reads as the server requires
    return _https_gopen(url)
