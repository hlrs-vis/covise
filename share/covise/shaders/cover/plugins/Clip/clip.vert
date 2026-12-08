// ---------------------------------------------------------------------------
// the clip shader (GLSL 150). Attached to every geode of a clipped target it:
//   - passes the vertex's ObjectsRoot-space position (computed with the
//     per-geode `clipWorldMatrix` uniform, which is what makes the boxes work
//     in the same space as the objects) and its normal,
//   - tests the world position of every fragment against all clip boxes and
//     discards the fragments that fall inside any box.
//
// Because the fragment shader takes over the fixed-function pipeline it also
// reproduces the target's own look: material (or vertex color) times an
// optional base texture, lit by the scene headlight (ambient + Lambert).
// The fixed-function attributes OSG always provides (osg_Vertex, osg_Normal,
// osg_Color, osg_TexCoord0) are safe to declare: OSG binds missing geometry
// attributes to constant defaults (normal = (0,0,0), color = (1,1,1,0),
// texcoord = (0,0)), which is exactly what the `clipHasNormal` /
// `clipHasVertexColor` / `clipHasTexture` guards are for.
// ---------------------------------------------------------------------------
// LEGACY GLSL (NO #version directive) - REQUIRED in this OSG 3.6.5 build.
// That build was compiled with OSG_GL_FIXED_FUNCTION_AVAILABLE=ON, which means:
//   * State sets _useModelViewAndProjectionUniforms = false, so the
//     osg_ModelViewMatrix / osg_ProjectionMatrix / osg_ModelViewProjectionMatrix
//     uniforms are NEVER applied (RenderLeaf only applies them when the flag is
//     true). Using them leaves them all-zero and projects every vertex to the
//     origin.
//   * State sets _useVertexAttributeAliasing = false, so OSG feeds the standard
//     fixed-function client arrays, i.e. the BUILT-IN gl_Vertex / gl_Normal /
//     gl_Color / gl_MultiTexCoord0 attributes (NOT the osg_* aliases).
//   * A "#version 150" (>= 140) program has the pre-140 built-ins removed
//     (gl_ModelViewProjectionMatrix, gl_Vertex, gl_MultiTexCoord0, ...), so it
//     CANNOT use the fixed-function matrices and FAILS to compile (error C7616);
//     OSG then silently falls back to no program -> nothing gets cut.
// The only configuration that both compiles AND receives real matrix + vertex
// data in this build is legacy GLSL: built-in attributes +
// gl_ModelViewProjectionMatrix; both requirements hold for the shaders below.

uniform mat4 clipWorldMatrix;
varying vec4 clipRootPos;
varying vec3 clipNormal; 
varying vec4 clipColor;
varying vec2 clipTexCoord;

void main()
{
    clipRootPos = clipWorldMatrix * gl_Vertex;

    // proper normal transform (inverse transpose), safe for scaled targets
    clipNormal = transpose(inverse(mat3(clipWorldMatrix))) * gl_Normal;
    clipColor = gl_Color;
    clipTexCoord = gl_MultiTexCoord0.xy;

    // gl_ModelViewProjectionMatrix is the fixed-function built-in (object ->
    // clip). Positioning uses the *local* vertex; clipRootPos (which has
    // clipWorldMatrix applied) is only for the box test in the fragment shader.
    gl_Position = gl_ModelViewProjectionMatrix * gl_Vertex;
}
