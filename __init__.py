# Geekatplay Studio - Vladimir Chopine - geekatplay.com
from typing_extensions import override

from comfy_api.latest import ComfyExtension, io

from .nodes import NODES

WEB_DIRECTORY = "./web"


class GenerativeUpscalerExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return NODES


async def comfy_entrypoint() -> GenerativeUpscalerExtension:
    return GenerativeUpscalerExtension()
