# Experimental speed projection

Speed projection is off by default. To use this option with Qwen3.8-Flash-Next, pass the path to a compatible
local GGUF control vector as `--experimental-speed-projection /path/to/vector.gguf`. This source tree
contains no projection vector.

With a vector loaded, the Sampling drawer and the API field `"experimental_speed_projection": false`
switch it off per request. See [Experimental speed projection](../../../docs/DETAILS.md#experimental-speed-projection).
