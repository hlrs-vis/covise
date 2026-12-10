// ---------------------------------------------------------------------------
// the clip shader (legacy GLSL - see the block below for why). Attached to
// every geode of a clipped target it:
//   - passes the vertex's ObjectsRoot-space position (computed with the
//     per-geode `clipWorldMatrix` uniform, which is what makes the boxes work
//     in the same space as the objects), its eye-space normal, its vertex
//     color + texcoord,
//   - tests the world position of every fragment against all clip boxes and
//     discards the fragments that fall inside any box.
//
// Because the fragment shader takes over the fixed-function pipeline it
// reproduces the target's own look. COVER lights the object scene (the scene
// root state set enables GL_LIGHTING with the global material Ka=0.2/Kd=1.0
// under the "Sun" headlight), so:
//   - bare / vertex-colored geometry is re-lit in the fragment shader with the
//     same headlight (see clip.frag) -> matches the native per-face grey;
//   - textured geometry is kept unlit (vertexColor * texture), because
//     re-lighting photogrammetry tiles washed them out.
//
// clipNormal is transformed into EYE/VIEW space with gl_NormalMatrix (the
// fixed-function modelview normal matrix). That is what makes the fixed
// view-space headlight direction in the fragment shader correct without any
// per-frame uniform: the camera rotation is already baked in.
//
// The fixed-function attributes OSG always provides (osg_Vertex, osg_Normal,
// osg_Color, osg_MultiTexCoord0) are safe to declare: OSG binds missing
// geometry attributes to constant defaults (normal = (0,0,0),
// color = (1,1,1,0), texcoord = (0,0)).
// ---------------------------------------------------------------------------
// LEGACY GLSL (NO #version directive) - REQUIRED in this OSG 3.6.5 build.
// That build was compiled with OSG_GL_FIXED_FUNCTION_AVAILABLE=ON, which means:
//   - `#version 150` (or any 130+ fragment `#version` on the VERTEX stage that
//     relies on the fixed-function built-ins) FAILS to compile; the error
//     surface is "C7616" / program creation failure,
//   - and OSG then SILENTLY falls back to no program -> the boxes never cut.
// The only configuration that both compiles AND receives real matrix + vertex
// data in this build is legacy GLSL: built-in attributes +
// gl_ModelViewProjectionMatrix; both requirements hold for the shaders below.

uniform mat4 clipWorldMatrix;
varying vec4 clipRootPos;
varying vec3 clipNormal; // normal in EYE/VIEW space (gl_NormalMatrix * gl_Normal)
varying vec4 clipColor;
varying vec2 clipTexCoord;

void main()
{
    clipRootPos = clipWorldMatrix * gl_Vertex;
    clipNormal = gl_NormalMatrix * gl_Normal;
    clipColor = gl_Color;
    clipTexCoord = gl_MultiTexCoord0.xy;

    // gl_ModelViewProjectionMatrix is the fixed-function built-in (object ->
    // clip). Positioning uses the *local* vertex; clipRootPos (which has
    // clipWorldMatrix applied) is only for the box test in the fragment shader.
    gl_Position = gl_ModelViewProjectionMatrix * gl_Vertex;
}
