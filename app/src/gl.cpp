#include "gl.h"

namespace gl {

GLuint(APIENTRY *CreateShader)(GLenum);
void(APIENTRY *ShaderSource)(GLuint, GLsizei, const GLchar *const *, const GLint *);
void(APIENTRY *CompileShader)(GLuint);
void(APIENTRY *GetShaderiv)(GLuint, GLenum, GLint *);
void(APIENTRY *GetShaderInfoLog)(GLuint, GLsizei, GLsizei *, GLchar *);
void(APIENTRY *DeleteShader)(GLuint);
GLuint(APIENTRY *CreateProgram)();
void(APIENTRY *AttachShader)(GLuint, GLuint);
void(APIENTRY *BindAttribLocation)(GLuint, GLuint, const GLchar *);
void(APIENTRY *LinkProgram)(GLuint);
void(APIENTRY *GetProgramiv)(GLuint, GLenum, GLint *);
void(APIENTRY *GetProgramInfoLog)(GLuint, GLsizei, GLsizei *, GLchar *);
void(APIENTRY *UseProgram)(GLuint);
GLint(APIENTRY *GetUniformLocation)(GLuint, const GLchar *);
void(APIENTRY *Uniform1f)(GLint, GLfloat);
void(APIENTRY *Uniform3f)(GLint, GLfloat, GLfloat, GLfloat);
void(APIENTRY *Uniform4f)(GLint, GLfloat, GLfloat, GLfloat, GLfloat);
void(APIENTRY *UniformMatrix4fv)(GLint, GLsizei, GLboolean, const GLfloat *);
void(APIENTRY *GenVertexArrays)(GLsizei, GLuint *);
void(APIENTRY *BindVertexArray)(GLuint);
void(APIENTRY *DeleteVertexArrays)(GLsizei, const GLuint *);
void(APIENTRY *GenBuffers)(GLsizei, GLuint *);
void(APIENTRY *BindBuffer)(GLenum, GLuint);
void(APIENTRY *BufferData)(GLenum, GLsizeiptr, const void *, GLenum);
void(APIENTRY *BufferSubData)(GLenum, GLintptr, GLsizeiptr, const void *);
void(APIENTRY *DeleteBuffers)(GLsizei, const GLuint *);
void(APIENTRY *EnableVertexAttribArray)(GLuint);
void(APIENTRY *VertexAttribPointer)(GLuint, GLint, GLenum, GLboolean, GLsizei, const void *);

const char *load() {
#define LOAD(name)                                                        \
  name = reinterpret_cast<decltype(name)>(wglGetProcAddress("gl" #name)); \
  if (!name) return "gl" #name;
  LOAD(CreateShader) LOAD(ShaderSource) LOAD(CompileShader) LOAD(GetShaderiv)
  LOAD(GetShaderInfoLog) LOAD(DeleteShader) LOAD(CreateProgram) LOAD(AttachShader)
  LOAD(BindAttribLocation) LOAD(LinkProgram) LOAD(GetProgramiv) LOAD(GetProgramInfoLog)
  LOAD(UseProgram) LOAD(GetUniformLocation) LOAD(Uniform1f) LOAD(Uniform3f) LOAD(Uniform4f)
  LOAD(UniformMatrix4fv) LOAD(GenVertexArrays) LOAD(BindVertexArray) LOAD(DeleteVertexArrays)
  LOAD(GenBuffers) LOAD(BindBuffer) LOAD(BufferData) LOAD(BufferSubData) LOAD(DeleteBuffers)
  LOAD(EnableVertexAttribArray) LOAD(VertexAttribPointer)
#undef LOAD
  return nullptr;
}

static GLuint compile(GLenum type, const char *source, std::string &log) {
  GLuint shader = CreateShader(type);
  ShaderSource(shader, 1, &source, nullptr);
  CompileShader(shader);
  GLint ok = 0;
  GetShaderiv(shader, GL_COMPILE_STATUS, &ok);
  if (!ok) {
    char text[2048] = "";
    GetShaderInfoLog(shader, sizeof(text), nullptr, text);
    log += text;
    DeleteShader(shader);
    return 0;
  }
  return shader;
}

GLuint buildProgram(const char *vertex, const char *fragment, const char *const *attributes,
                    std::string &log) {
  GLuint vs = compile(GL_VERTEX_SHADER, vertex, log);
  GLuint fs = compile(GL_FRAGMENT_SHADER, fragment, log);
  if (!vs || !fs) return 0;
  GLuint program = CreateProgram();
  AttachShader(program, vs);
  AttachShader(program, fs);
  for (GLuint i = 0; attributes && attributes[i]; i++) BindAttribLocation(program, i, attributes[i]);
  LinkProgram(program);
  DeleteShader(vs);
  DeleteShader(fs);
  GLint ok = 0;
  GetProgramiv(program, GL_LINK_STATUS, &ok);
  if (!ok) {
    char text[2048] = "";
    GetProgramInfoLog(program, sizeof(text), nullptr, text);
    log += text;
    return 0;
  }
  return program;
}

}  // namespace gl
