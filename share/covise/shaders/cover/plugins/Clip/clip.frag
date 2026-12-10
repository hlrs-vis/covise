#version 130
// Legacy GLSL fragment shader (see clip.vert for why legacy is required).
// NOTE the box loop: the upper bound must be a *constant* (16) so the loop index
// is a valid constant-index-expression for the uniform array access clipBoxMin[i]
// (GLSL well-formed-loop rule). clipBoxCount is enforced with an early break.

uniform int clipBoxCount;
uniform vec3 clipBoxMin[16];
uniform vec3 clipBoxMax[16];
uniform int clipHasTexture;
uniform int clipHasVertexColor;
uniform sampler2D clipBaseTexture;
varying vec4 clipRootPos;
varying vec3 clipNormal; // normal in EYE/VIEW space (clip.vert: gl_NormalMatrix*gl_Normal)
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

    // ---- reproduce the target's own look ----
    //
    // COVER lights the object scene: the scene root state set enables
    // GL_LIGHTING with the GLOBAL material (Ka=0.2, Kd=1.0) under the "Sun"
    // headlight (coVRLighting, a VIEW-SPACE light: LightModel LocalViewer=true,
    // far away at (0,-10000,10000) in view space, diffuse (1,1,1), ambient
    // (0.3,0.3,0.3); specular is OFF by default). Bare geometry (no texture)
    // inherits that global material and is per-vertex lit (OSG generates the
    // normals), which is what gives the terrain its per-face grey gradient.
    //
    // The fragment shader takes over the pipeline, so we reproduce that:
    //   * TEXTURED targets (photogrammetry tiles) -> UNLIT vertexColor*texture.
    //     Re-lighting them washed them out / read as white; the faithful look
    //     for tiles is exactly vertexColor*texture, so keep them flat.
    //   * BARE / vertex-colored (no texture) targets -> headlight Lambert with
    //     the global material, using the EYE-SPACE normal (clipNormal) and the
    //     fixed EYE-SPACE headlight direction. This matches the native render
    //     by construction (same normals, same light, same material).
    vec4 tcol = vec4(1.0);
    if (clipHasTexture == 1)
    {
        tcol = texture2D(clipBaseTexture, clipTexCoord);
        vec3 vc = (clipHasVertexColor == 1) ? clipColor.rgb : vec3(1.0);
        gl_FragColor = vec4(vc * tcol.rgb, 1.0);
        return;
    }

    // bare / vertex-colored: headlight Lambert (no specular, as native).
    // clipNormal is already in view space (gl_NormalMatrix in clip.vert), so it
    // is directly against the view-space headlight direction.
    vec3 vc = (clipHasVertexColor == 1) ? clipColor.rgb : vec3(1.0);
    vec3 N = normalize(clipNormal);
    vec3 L = normalize(vec3(0.0, -1.0, 1.0)); // "Sun" headlight, view space
    float diff = max(dot(N, L), 0.0);
    const vec3 Ka = vec3(0.2); // global material ambient
    const vec3 Kd = vec3(1.0); // global material diffuse
    const vec3 La = vec3(0.3); // headlight ambient
    const vec3 Ld = vec3(1.0); // headlight diffuse
    vec3 lit = Ka * La + Kd * Ld * diff;
    gl_FragColor = vec4(lit * vc * tcol.rgb, 1.0);
}
