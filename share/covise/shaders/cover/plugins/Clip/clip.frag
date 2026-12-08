#version 130
// Legacy GLSL fragment shader (see clip.vert for why legacy is required).
// NOTE the box loop: the upper bound must be a *constant* (16) so the loop index
// is a valid constant-index-expression for the uniform array access clipBoxMin[i]
// (GLSL well-formed-loop rule). clipBoxCount is enforced with an early break.

uniform int clipBoxCount;
uniform vec3 clipBoxMin[16];
uniform vec3 clipBoxMax[16];
uniform vec4 clipLightPos;
uniform vec3 clipLightDiffuse;
uniform vec3 clipLightAmbient;
uniform vec3 clipMatDiffuse;
uniform vec3 clipMatAmbient;
uniform int clipHasTexture;
uniform int clipHasNormal;
uniform int clipHasVertexColor;
uniform sampler2D clipBaseTexture;
varying vec4 clipRootPos;
varying vec3 clipNormal;
varying vec4 clipColor;
varying vec2 clipTexCoord;

void main()
{
    // ---- the cut: discard fragments inside any clip box ----
    int inBox = 0;
    for (int i = 0; i < 16; ++i)
    {
        if (i >= clipBoxCount)
            break;
        if (clipRootPos.x > clipBoxMin[i].x && clipRootPos.x < clipBoxMax[i].x &&
            clipRootPos.y > clipBoxMin[i].y && clipRootPos.y < clipBoxMax[i].y &&
            clipRootPos.z > clipBoxMin[i].z && clipRootPos.z < clipBoxMax[i].z)
            inBox = 1;
    }
    if (inBox == 1)
        discard;

    // ---- reproduce the target's own look. COVER renders scene models with
    // fixed-function UNLIT (it never enables GL_LIGHTING on model nodes; the
    // headlight only affects explicitly-lit UI). Measured pixel-identical for
    // photogrammetry tiles: color == vertexColor * texture. An NdotL term here
    // would *dim* the tiles (e.g. x0.61 for normal-less geometry with the
    // fallback normal) and read as washed-out grey. Render flat.
    vec4 tcol = vec4(1.0);
    if (clipHasTexture == 1)
        tcol = texture2D(clipBaseTexture, clipTexCoord);
    vec3 vc = (clipHasVertexColor == 1) ? clipColor.rgb : vec3(1.0);
    gl_FragColor = vec4(vc * tcol.rgb, 1.0);
}
