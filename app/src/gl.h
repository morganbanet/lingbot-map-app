// The handful of modern OpenGL entry points the viewer needs, loaded from the
// driver at start-up. Windows' own gl.h only declares OpenGL 1.1.
#pragma once

#include "common.h"

#include <GL/gl.h>
#include <cstddef>

#define GL_ARRAY_BUFFER 0x8892
#define GL_STATIC_DRAW 0x88E4
#define GL_DYNAMIC_DRAW 0x88E8
#define GL_FRAGMENT_SHADER 0x8B30
#define GL_VERTEX_SHADER 0x8B31
#define GL_COMPILE_STATUS 0x8B81
#define GL_LINK_STATUS 0x8B82
#define GL_PROGRAM_POINT_SIZE 0x8642
#define GL_CLAMP_TO_EDGE 0x812F
#define GL_MULTISAMPLE 0x809D

namespace gl {

typedef char GLchar;
typedef ptrdiff_t GLsizeiptr;
typedef ptrdiff_t GLintptr;

extern GLuint(APIENTRY *CreateShader)(GLenum);
extern void(APIENTRY *ShaderSource)(GLuint, GLsizei, const GLchar *const *, const GLint *);
extern void(APIENTRY *CompileShader)(GLuint);
extern void(APIENTRY *GetShaderiv)(GLuint, GLenum, GLint *);
extern void(APIENTRY *GetShaderInfoLog)(GLuint, GLsizei, GLsizei *, GLchar *);
extern void(APIENTRY *DeleteShader)(GLuint);
extern GLuint(APIENTRY *CreateProgram)();
extern void(APIENTRY *AttachShader)(GLuint, GLuint);
extern void(APIENTRY *BindAttribLocation)(GLuint, GLuint, const GLchar *);
extern void(APIENTRY *LinkProgram)(GLuint);
extern void(APIENTRY *GetProgramiv)(GLuint, GLenum, GLint *);
extern void(APIENTRY *GetProgramInfoLog)(GLuint, GLsizei, GLsizei *, GLchar *);
extern void(APIENTRY *UseProgram)(GLuint);
extern GLint(APIENTRY *GetUniformLocation)(GLuint, const GLchar *);
extern void(APIENTRY *Uniform1f)(GLint, GLfloat);
extern void(APIENTRY *Uniform3f)(GLint, GLfloat, GLfloat, GLfloat);
extern void(APIENTRY *Uniform4f)(GLint, GLfloat, GLfloat, GLfloat, GLfloat);
extern void(APIENTRY *UniformMatrix4fv)(GLint, GLsizei, GLboolean, const GLfloat *);
extern void(APIENTRY *GenVertexArrays)(GLsizei, GLuint *);
extern void(APIENTRY *BindVertexArray)(GLuint);
extern void(APIENTRY *DeleteVertexArrays)(GLsizei, const GLuint *);
extern void(APIENTRY *GenBuffers)(GLsizei, GLuint *);
extern void(APIENTRY *BindBuffer)(GLenum, GLuint);
extern void(APIENTRY *BufferData)(GLenum, GLsizeiptr, const void *, GLenum);
extern void(APIENTRY *BufferSubData)(GLenum, GLintptr, GLsizeiptr, const void *);
extern void(APIENTRY *DeleteBuffers)(GLsizei, const GLuint *);
extern void(APIENTRY *EnableVertexAttribArray)(GLuint);
extern void(APIENTRY *VertexAttribPointer)(GLuint, GLint, GLenum, GLboolean, GLsizei, const void *);

/** Load the functions above from the current context. Returns the first missing name, or null. */
const char *load();

/**
 * Compile and link a program. `attributes` is a null-terminated list of names
 * bound to locations 0, 1, 2... Returns 0 and fills `log` on failure.
 */
GLuint buildProgram(const char *vertex, const char *fragment, const char *const *attributes,
                    std::string &log);

}  // namespace gl
