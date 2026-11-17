"""The processing agent: an Oh My Pi (omp) agent with vision that runs the studio end to end through MCP tools.

    settings.py   on / off and the OpenAI-compatible LLM endpoint (web UI: Agent settings)
    omp.py        one ``omp --mode rpc`` process per task, its event stream turned into a chat
    tasks.py      tasks on disk, the agent's workspace (skills, notes), omp's per-task config, lifecycle
    mcp.py        a small MCP server (Streamable HTTP, JSON responses) for omp to call back on
    tools.py      the MCP tools: datasets, the pipeline, Siril scripts, external tools, eyes, reference imagery
    ops.py        the heavy operations, run by the server's job queue (kind "agent")
    imaging.py    reading, stretching, cropping and measuring images
    reference.py  SIMBAD, Wikipedia, NASA images, survey cutouts (CDS hips2fits) on an image's plate solution
    routes.py     the HTTP routes: /api/agent/* and /mcp/<task>
"""


def mount(app, srv):
    from .routes import mount as _mount
    return _mount(app, srv)
