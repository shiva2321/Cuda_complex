#define Py_LIMITED_API 0x030B0000
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <cplx/c_api.h>
#include <stdint.h>

typedef struct {
    int32_t device_type;
    int32_t device_id;
} DLDevice;

typedef struct {
    uint8_t code;
    uint8_t bits;
    uint16_t lanes;
} DLDataType;

typedef struct {
    void* data;
    DLDevice device;
    int32_t ndim;
    DLDataType dtype;
    const int64_t* shape;
    const int64_t* strides;
    uint64_t byte_offset;
} DLTensor;

typedef struct DLManagedTensor {
    DLTensor dl_tensor;
    void* manager_ctx;
    void (*deleter)(struct DLManagedTensor* self);
} DLManagedTensor;

typedef struct {
    DLManagedTensor* managed;
    int64_t shape[8];
    int64_t strides[8];
    cplx_tensor_desc_t desc;
} UnpackedTensor;

static void release_unpacked(UnpackedTensor* t) {
    if (t && t->managed) {
        if (t->managed->deleter) {
            t->managed->deleter(t->managed);
        }
        t->managed = NULL;
    }
}

static int map_dl_dtype(DLDataType dt, int allow_cbf16_pair, int32_t* out_cplx_dtype) {
    if (dt.lanes != 1) {
        return 0;
    }
    if (dt.code == 0U && dt.bits == 32) { /* kDLInt32 */
        *out_cplx_dtype = CPLX_DTYPE_I32;
        return 1;
    } else if (dt.code == 0U && dt.bits == 8) { /* kDLInt8 */
        *out_cplx_dtype = CPLX_DTYPE_I8;
        return 1;
    } else if (dt.code == 1U && dt.bits == 8) { /* kDLUInt8 */
        *out_cplx_dtype = CPLX_DTYPE_U8;
        return 1;
    } else if (dt.code == 2U) { /* kDLFloat */
        if (dt.bits == 16) { *out_cplx_dtype = CPLX_DTYPE_F16; return 1; }
        if (dt.bits == 32) { *out_cplx_dtype = CPLX_DTYPE_F32; return 1; }
        if (dt.bits == 64) { *out_cplx_dtype = CPLX_DTYPE_F64; return 1; }
    } else if (dt.code == 4U && dt.bits == 16) { /* kDLBfloat */
        *out_cplx_dtype = allow_cbf16_pair ? CPLX_DTYPE_CBF16 : CPLX_DTYPE_BF16;
        return 1;
    } else if (dt.code == 5U) { /* kDLComplex */
        if (dt.bits == 32)  { *out_cplx_dtype = CPLX_DTYPE_CHALF; return 1; }
        if (dt.bits == 64)  { *out_cplx_dtype = CPLX_DTYPE_CFLOAT; return 1; }
        if (dt.bits == 128) { *out_cplx_dtype = CPLX_DTYPE_CDOUBLE; return 1; }
    }
    return 0;
}

static int unpack_tensor_arg(PyObject* obj, int mode, UnpackedTensor* out) {
    /* mode: 0 = required complex (accepts kDLComplex or [..., 2] bf16),
     *       1 = required real float,
     *       2 = complex_or_real (e.g. rmsnorm gamma, softmax real/complex out),
     *       3 = required int32 (e.g. maxpool indices) */
    out->managed = NULL;
    if (obj == Py_None) {
        PyErr_SetString(PyExc_ValueError, "Unexpected None for required DLPack tensor");
        return 0;
    }
    if (!PyCapsule_IsValid(obj, "dltensor")) {
        PyErr_SetString(PyExc_TypeError, "Expected valid 'dltensor' PyCapsule");
        return 0;
    }
    DLManagedTensor* m = (DLManagedTensor*)PyCapsule_GetPointer(obj, "dltensor");
    if (!m) return 0;
    if (PyCapsule_SetName(obj, "used_dltensor") != 0) return 0;
    out->managed = m;

    const DLTensor* d = &m->dl_tensor;
    if (d->device.device_type != 2 /* kDLCUDA */) {
        PyErr_SetString(PyExc_ValueError, "Tensor must reside on CUDA device (kDLCUDA)");
        release_unpacked(out);
        return 0;
    }
    if (d->ndim < 0 || d->ndim > 8) {
        PyErr_SetString(PyExc_ValueError, "Tensor ndim must be in [0, 8]");
        release_unpacked(out);
        return 0;
    }

    const int is_bf16 = (d->dtype.code == 4U && d->dtype.bits == 16 && d->dtype.lanes == 1);
    const int is_complex = (d->dtype.code == 5U);
    const int is_i32 = (d->dtype.code == 0U && d->dtype.bits == 32 && d->dtype.lanes == 1);
    const int is_i8 = (d->dtype.code == 0U && d->dtype.bits == 8 && d->dtype.lanes == 1);
    const int is_u8 = (d->dtype.code == 1U && d->dtype.bits == 8 && d->dtype.lanes == 1);
    int as_cbf16_pair = 0;

    if (mode == 0) {
        if (is_bf16) {
            if (d->ndim < 1 || d->shape[d->ndim - 1] != 2) {
                PyErr_SetString(PyExc_ValueError, "cbf16 tensor must be bfloat16 with trailing dim == 2");
                release_unpacked(out);
                return 0;
            }
            if (d->strides && d->strides[d->ndim - 1] != 1) {
                PyErr_SetString(PyExc_ValueError, "cbf16 trailing dim-2 must be contiguous");
                release_unpacked(out);
                return 0;
            }
            as_cbf16_pair = 1;
        } else if (!is_complex) {
            PyErr_SetString(PyExc_TypeError, "Expected complex tensor (chalf/cfloat/cdouble or [..., 2] bf16)");
            release_unpacked(out);
            return 0;
        }
    } else if (mode == 1) {
        if (is_complex || is_i32 || is_i8 || is_u8) {
            PyErr_SetString(PyExc_TypeError, "Expected real floating-point tensor");
            release_unpacked(out);
            return 0;
        }
    } else if (mode == 2) {
        if (is_i32 || is_i8 || is_u8) {
            PyErr_SetString(PyExc_TypeError, "Expected floating-point or complex tensor");
            release_unpacked(out);
            return 0;
        }
        if (is_bf16 && d->ndim == 2 && d->shape[1] == 2) {
            as_cbf16_pair = 1;
        }
    } else if (mode == 3) {
        if (!is_i32) {
            PyErr_SetString(PyExc_TypeError, "Expected int32 tensor");
            release_unpacked(out);
            return 0;
        }
    } else if (mode == 4) {
        if (!is_u8) {
            PyErr_SetString(PyExc_TypeError, "Expected uint8 tensor");
            release_unpacked(out);
            return 0;
        }
    } else if (mode == 5) {
        if (!is_i8) {
            PyErr_SetString(PyExc_TypeError, "Expected int8 tensor");
            release_unpacked(out);
            return 0;
        }
    }

    int32_t mapped_dtype = -1;
    if (!map_dl_dtype(d->dtype, as_cbf16_pair, &mapped_dtype)) {
        PyErr_SetString(PyExc_TypeError, "Unsupported DLDataType");
        release_unpacked(out);
        return 0;
    }

    const int32_t eff_ndim = as_cbf16_pair ? (d->ndim - 1) : d->ndim;
    for (int32_t i = 0; i < eff_ndim; ++i) {
        out->shape[i] = d->shape[i];
        if (d->strides) {
            if (as_cbf16_pair) {
                if (d->strides[i] % 2 != 0 && d->shape[i] != 1) {
                    PyErr_SetString(PyExc_ValueError, "cbf16 strides must be multiples of 2 elements");
                    release_unpacked(out);
                    return 0;
                }
                out->strides[i] = (d->shape[i] == 1) ? 1 : (d->strides[i] / 2);
            } else {
                out->strides[i] = d->strides[i];
            }
        }
    }

    out->desc.data = d->data ? ((char*)d->data + d->byte_offset) : NULL;
    out->desc.ndim = eff_ndim;
    out->desc.dtype = mapped_dtype;
    out->desc.shape = (eff_ndim > 0) ? out->shape : NULL;
    out->desc.strides = (d->strides && eff_ndim > 0) ? out->strides : NULL;
    out->desc.device_id = d->device.device_id;
    return 1;
}

static int unpack_optional(PyObject* obj, int mode, UnpackedTensor* out, const cplx_tensor_desc_t** desc_ptr) {
    if (obj == Py_None) {
        out->managed = NULL;
        *desc_ptr = NULL;
        return 1;
    }
    if (!unpack_tensor_arg(obj, mode, out)) {
        return 0;
    }
    *desc_ptr = &out->desc;
    return 1;
}

static PyObject* check_rc(int32_t rc) {
    if (rc != 0) {
        const char* msg = cplx_last_error();
        return PyErr_Format(PyExc_RuntimeError, "cplx kernel failed (%d): %s",
                            rc, (msg && msg[0]) ? msg : "unknown error");
    }
    Py_RETURN_NONE;
}

/* Python bindings */

static PyObject* py_modrelu_fwd(PyObject* s, PyObject* args) {
    (void)s;
    PyObject *oz, *ob, *oo;
    float eps = 1e-6f;
    unsigned long long stream = 0;
    if (!PyArg_ParseTuple(args, "OOOfK", &oz, &ob, &oo, &eps, &stream)) return NULL;
    UnpackedTensor z, b, o;
    if (!unpack_tensor_arg(oz, 0, &z)) return NULL;
    if (!unpack_tensor_arg(ob, 1, &b)) { release_unpacked(&z); return NULL; }
    if (!unpack_tensor_arg(oo, 0, &o)) { release_unpacked(&z); release_unpacked(&b); return NULL; }
    int32_t rc = cplx_modrelu_fwd(&z.desc, &b.desc, &o.desc, eps, (void*)(uintptr_t)stream);
    release_unpacked(&z); release_unpacked(&b); release_unpacked(&o);
    return check_rc(rc);
}

static PyObject* py_modrelu_bwd(PyObject* s, PyObject* args) {
    (void)s;
    PyObject *ogo, *oz, *ob, *ogz, *ogb;
    float eps = 1e-6f;
    unsigned long long stream = 0;
    if (!PyArg_ParseTuple(args, "OOOOOfK", &ogo, &oz, &ob, &ogz, &ogb, &eps, &stream)) return NULL;
    UnpackedTensor go, z, b, gz, gb;
    const cplx_tensor_desc_t* pgb = NULL;
    if (!unpack_tensor_arg(ogo, 0, &go)) return NULL;
    if (!unpack_tensor_arg(oz, 0, &z)) { release_unpacked(&go); return NULL; }
    if (!unpack_tensor_arg(ob, 1, &b)) { release_unpacked(&go); release_unpacked(&z); return NULL; }
    if (!unpack_tensor_arg(ogz, 0, &gz)) { release_unpacked(&go); release_unpacked(&z); release_unpacked(&b); return NULL; }
    if (!unpack_optional(ogb, 1, &gb, &pgb)) { release_unpacked(&go); release_unpacked(&z); release_unpacked(&b); release_unpacked(&gz); return NULL; }
    int32_t rc = cplx_modrelu_bwd(&go.desc, &z.desc, &b.desc, &gz.desc, pgb, eps, (void*)(uintptr_t)stream);
    release_unpacked(&go); release_unpacked(&z); release_unpacked(&b); release_unpacked(&gz); release_unpacked(&gb);
    return check_rc(rc);
}

static PyObject* py_cardioid_fwd(PyObject* s, PyObject* args) {
    (void)s;
    PyObject *oz, *oo;
    float eps = 1e-12f;
    unsigned long long stream = 0;
    if (!PyArg_ParseTuple(args, "OOfK", &oz, &oo, &eps, &stream)) return NULL;
    UnpackedTensor z, o;
    if (!unpack_tensor_arg(oz, 0, &z)) return NULL;
    if (!unpack_tensor_arg(oo, 0, &o)) { release_unpacked(&z); return NULL; }
    int32_t rc = cplx_cardioid_fwd(&z.desc, &o.desc, eps, (void*)(uintptr_t)stream);
    release_unpacked(&z); release_unpacked(&o);
    return check_rc(rc);
}

static PyObject* py_cardioid_bwd(PyObject* s, PyObject* args) {
    (void)s;
    PyObject *ogo, *oz, *ogz;
    float eps = 1e-12f;
    unsigned long long stream = 0;
    if (!PyArg_ParseTuple(args, "OOOfK", &ogo, &oz, &ogz, &eps, &stream)) return NULL;
    UnpackedTensor go, z, gz;
    if (!unpack_tensor_arg(ogo, 0, &go)) return NULL;
    if (!unpack_tensor_arg(oz, 0, &z)) { release_unpacked(&go); return NULL; }
    if (!unpack_tensor_arg(ogz, 0, &gz)) { release_unpacked(&go); release_unpacked(&z); return NULL; }
    int32_t rc = cplx_cardioid_bwd(&go.desc, &z.desc, &gz.desc, eps, (void*)(uintptr_t)stream);
    release_unpacked(&go); release_unpacked(&z); release_unpacked(&gz);
    return check_rc(rc);
}

static PyObject* py_zrelu_fwd(PyObject* s, PyObject* args) {
    (void)s;
    PyObject *oz, *oo; unsigned long long stream = 0;
    if (!PyArg_ParseTuple(args, "OOK", &oz, &oo, &stream)) return NULL;
    UnpackedTensor z, o;
    if (!unpack_tensor_arg(oz, 0, &z)) return NULL;
    if (!unpack_tensor_arg(oo, 0, &o)) { release_unpacked(&z); return NULL; }
    int32_t rc = cplx_zrelu_fwd(&z.desc, &o.desc, (void*)(uintptr_t)stream);
    release_unpacked(&z); release_unpacked(&o);
    return check_rc(rc);
}

static PyObject* py_zrelu_bwd(PyObject* s, PyObject* args) {
    (void)s;
    PyObject *ogo, *oz, *ogz; unsigned long long stream = 0;
    if (!PyArg_ParseTuple(args, "OOOK", &ogo, &oz, &ogz, &stream)) return NULL;
    UnpackedTensor go, z, gz;
    if (!unpack_tensor_arg(ogo, 0, &go)) return NULL;
    if (!unpack_tensor_arg(oz, 0, &z)) { release_unpacked(&go); return NULL; }
    if (!unpack_tensor_arg(ogz, 0, &gz)) { release_unpacked(&go); release_unpacked(&z); return NULL; }
    int32_t rc = cplx_zrelu_bwd(&go.desc, &z.desc, &gz.desc, (void*)(uintptr_t)stream);
    release_unpacked(&go); release_unpacked(&z); release_unpacked(&gz);
    return check_rc(rc);
}

static PyObject* py_crelu_fwd(PyObject* s, PyObject* args) {
    (void)s;
    PyObject *oz, *oo; unsigned long long stream = 0;
    if (!PyArg_ParseTuple(args, "OOK", &oz, &oo, &stream)) return NULL;
    UnpackedTensor z, o;
    if (!unpack_tensor_arg(oz, 0, &z)) return NULL;
    if (!unpack_tensor_arg(oo, 0, &o)) { release_unpacked(&z); return NULL; }
    int32_t rc = cplx_crelu_fwd(&z.desc, &o.desc, (void*)(uintptr_t)stream);
    release_unpacked(&z); release_unpacked(&o);
    return check_rc(rc);
}

static PyObject* py_crelu_bwd(PyObject* s, PyObject* args) {
    (void)s;
    PyObject *ogo, *oz, *ogz; unsigned long long stream = 0;
    if (!PyArg_ParseTuple(args, "OOOK", &ogo, &oz, &ogz, &stream)) return NULL;
    UnpackedTensor go, z, gz;
    if (!unpack_tensor_arg(ogo, 0, &go)) return NULL;
    if (!unpack_tensor_arg(oz, 0, &z)) { release_unpacked(&go); return NULL; }
    if (!unpack_tensor_arg(ogz, 0, &gz)) { release_unpacked(&go); release_unpacked(&z); return NULL; }
    int32_t rc = cplx_crelu_bwd(&go.desc, &z.desc, &gz.desc, (void*)(uintptr_t)stream);
    release_unpacked(&go); release_unpacked(&z); release_unpacked(&gz);
    return check_rc(rc);
}

static PyObject* py_rotary_fwd(PyObject* s, PyObject* args) {
    (void)s;
    PyObject *oz, *oc, *os_, *oo; unsigned long long stream = 0;
    if (!PyArg_ParseTuple(args, "OOOOK", &oz, &oc, &os_, &oo, &stream)) return NULL;
    UnpackedTensor z, c, sn, o;
    if (!unpack_tensor_arg(oz, 0, &z)) return NULL;
    if (!unpack_tensor_arg(oc, 1, &c)) { release_unpacked(&z); return NULL; }
    if (!unpack_tensor_arg(os_, 1, &sn)) { release_unpacked(&z); release_unpacked(&c); return NULL; }
    if (!unpack_tensor_arg(oo, 0, &o)) { release_unpacked(&z); release_unpacked(&c); release_unpacked(&sn); return NULL; }
    int32_t rc = cplx_rotary_fwd(&z.desc, &c.desc, &sn.desc, &o.desc, (void*)(uintptr_t)stream);
    release_unpacked(&z); release_unpacked(&c); release_unpacked(&sn); release_unpacked(&o);
    return check_rc(rc);
}

static PyObject* py_rotary_bwd(PyObject* s, PyObject* args) {
    (void)s;
    PyObject *ogo, *oz, *oc, *os_, *ogz; unsigned long long stream = 0;
    if (!PyArg_ParseTuple(args, "OOOOOK", &ogo, &oz, &oc, &os_, &ogz, &stream)) return NULL;
    UnpackedTensor go, z, c, sn, gz;
    if (!unpack_tensor_arg(ogo, 0, &go)) return NULL;
    if (!unpack_tensor_arg(oz, 0, &z)) { release_unpacked(&go); return NULL; }
    if (!unpack_tensor_arg(oc, 1, &c)) { release_unpacked(&go); release_unpacked(&z); return NULL; }
    if (!unpack_tensor_arg(os_, 1, &sn)) { release_unpacked(&go); release_unpacked(&z); release_unpacked(&c); return NULL; }
    if (!unpack_tensor_arg(ogz, 0, &gz)) { release_unpacked(&go); release_unpacked(&z); release_unpacked(&c); release_unpacked(&sn); return NULL; }
    int32_t rc = cplx_rotary_bwd(&go.desc, &z.desc, &c.desc, &sn.desc, &gz.desc, (void*)(uintptr_t)stream);
    release_unpacked(&go); release_unpacked(&z); release_unpacked(&c); release_unpacked(&sn); release_unpacked(&gz);
    return check_rc(rc);
}

static PyObject* py_layernorm_fwd(PyObject* s, PyObject* args) {
    (void)s;
    PyObject *ox, *og, *ob, *oo, *om, *ow;
    float eps = 1e-5f; unsigned long long stream = 0;
    if (!PyArg_ParseTuple(args, "OOOOOOfK", &ox, &og, &ob, &oo, &om, &ow, &eps, &stream)) return NULL;
    UnpackedTensor x, g, b, o, m, w;
    const cplx_tensor_desc_t *pg = NULL, *pb = NULL, *pm = NULL, *pw = NULL;
    if (!unpack_tensor_arg(ox, 0, &x)) return NULL;
    if (!unpack_optional(og, 1, &g, &pg) ||
        !unpack_optional(ob, 0, &b, &pb) ||
        !unpack_tensor_arg(oo, 0, &o) ||
        !unpack_optional(om, 0, &m, &pm) ||
        !unpack_optional(ow, 1, &w, &pw)) {
        release_unpacked(&x); release_unpacked(&g); release_unpacked(&b);
        release_unpacked(&o); release_unpacked(&m); release_unpacked(&w);
        return NULL;
    }
    int32_t rc = cplx_layernorm_fwd(&x.desc, pg, pb, &o.desc, pm, pw, eps, (void*)(uintptr_t)stream);
    release_unpacked(&x); release_unpacked(&g); release_unpacked(&b);
    release_unpacked(&o); release_unpacked(&m); release_unpacked(&w);
    return check_rc(rc);
}

static PyObject* py_layernorm_bwd(PyObject* s, PyObject* args) {
    (void)s;
    PyObject *ogo, *ox, *om, *ow, *og, *ogx, *ogg, *ogb;
    unsigned long long stream = 0;
    if (!PyArg_ParseTuple(args, "OOOOOOOOK", &ogo, &ox, &om, &ow, &og, &ogx, &ogg, &ogb, &stream)) return NULL;
    UnpackedTensor go, x, m, w, g, gx, gg, gb;
    const cplx_tensor_desc_t *pg = NULL, *pgg = NULL, *pgb = NULL;
    if (!unpack_tensor_arg(ogo, 0, &go) ||
        !unpack_tensor_arg(ox, 0, &x) ||
        !unpack_tensor_arg(om, 0, &m) ||
        !unpack_tensor_arg(ow, 1, &w) ||
        !unpack_optional(og, 1, &g, &pg) ||
        !unpack_tensor_arg(ogx, 0, &gx) ||
        !unpack_optional(ogg, 1, &gg, &pgg) ||
        !unpack_optional(ogb, 0, &gb, &pgb)) {
        release_unpacked(&go); release_unpacked(&x); release_unpacked(&m); release_unpacked(&w);
        release_unpacked(&g); release_unpacked(&gx); release_unpacked(&gg); release_unpacked(&gb);
        return NULL;
    }
    int32_t rc = cplx_layernorm_bwd(&go.desc, &x.desc, &m.desc, &w.desc, pg, &gx.desc, pgg, pgb, (void*)(uintptr_t)stream);
    release_unpacked(&go); release_unpacked(&x); release_unpacked(&m); release_unpacked(&w);
    release_unpacked(&g); release_unpacked(&gx); release_unpacked(&gg); release_unpacked(&gb);
    return check_rc(rc);
}

static PyObject* py_rmsnorm_fwd(PyObject* s, PyObject* args) {
    (void)s;
    PyObject *ox, *og, *oo, *oi; float eps = 1e-5f; unsigned long long stream = 0;
    if (!PyArg_ParseTuple(args, "OOOOfK", &ox, &og, &oo, &oi, &eps, &stream)) return NULL;
    UnpackedTensor x, g, o, inv;
    const cplx_tensor_desc_t *pg = NULL, *pi = NULL;
    if (!unpack_tensor_arg(ox, 0, &x) ||
        !unpack_optional(og, 2, &g, &pg) ||
        !unpack_tensor_arg(oo, 0, &o) ||
        !unpack_optional(oi, 1, &inv, &pi)) {
        release_unpacked(&x); release_unpacked(&g); release_unpacked(&o); release_unpacked(&inv);
        return NULL;
    }
    int32_t rc = cplx_rmsnorm_fwd(&x.desc, pg, &o.desc, pi, eps, (void*)(uintptr_t)stream);
    release_unpacked(&x); release_unpacked(&g); release_unpacked(&o); release_unpacked(&inv);
    return check_rc(rc);
}

static PyObject* py_rmsnorm_bwd(PyObject* s, PyObject* args) {
    (void)s;
    PyObject *ogo, *ox, *oi, *og, *ogx, *ogg; unsigned long long stream = 0;
    if (!PyArg_ParseTuple(args, "OOOOOOK", &ogo, &ox, &oi, &og, &ogx, &ogg, &stream)) return NULL;
    UnpackedTensor go, x, inv, g, gx, gg;
    const cplx_tensor_desc_t *pg = NULL, *pgg = NULL;
    if (!unpack_tensor_arg(ogo, 0, &go) ||
        !unpack_tensor_arg(ox, 0, &x) ||
        !unpack_tensor_arg(oi, 1, &inv) ||
        !unpack_optional(og, 2, &g, &pg) ||
        !unpack_tensor_arg(ogx, 0, &gx) ||
        !unpack_optional(ogg, 2, &gg, &pgg)) {
        release_unpacked(&go); release_unpacked(&x); release_unpacked(&inv);
        release_unpacked(&g); release_unpacked(&gx); release_unpacked(&gg);
        return NULL;
    }
    int32_t rc = cplx_rmsnorm_bwd(&go.desc, &x.desc, &inv.desc, pg, &gx.desc, pgg, (void*)(uintptr_t)stream);
    release_unpacked(&go); release_unpacked(&x); release_unpacked(&inv);
    release_unpacked(&g); release_unpacked(&gx); release_unpacked(&gg);
    return check_rc(rc);
}

static PyObject* py_diag_scan_fwd(PyObject* s, PyObject* args) {
    (void)s;
    PyObject *oa, *ou, *oh0, *oo; int layout_t_inner = 0; unsigned long long stream = 0;
    if (!PyArg_ParseTuple(args, "OOOOiK", &oa, &ou, &oh0, &oo, &layout_t_inner, &stream)) return NULL;
    UnpackedTensor a, u, h0, o;
    const cplx_tensor_desc_t* ph0 = NULL;
    if (!unpack_tensor_arg(oa, 0, &a) ||
        !unpack_tensor_arg(ou, 0, &u) ||
        !unpack_optional(oh0, 0, &h0, &ph0) ||
        !unpack_tensor_arg(oo, 0, &o)) {
        release_unpacked(&a); release_unpacked(&u); release_unpacked(&h0); release_unpacked(&o);
        return NULL;
    }
    int32_t rc = cplx_diag_scan_fwd(&a.desc, &u.desc, ph0, &o.desc, layout_t_inner, (void*)(uintptr_t)stream);
    release_unpacked(&a); release_unpacked(&u); release_unpacked(&h0); release_unpacked(&o);
    return check_rc(rc);
}

static PyObject* py_diag_scan_bwd(PyObject* s, PyObject* args) {
    (void)s;
    PyObject *oa, *ohf, *oh0, *ogh, *oga, *ogu, *ogh0; int layout_t_inner = 0; unsigned long long stream = 0;
    if (!PyArg_ParseTuple(args, "OOOOOOOiK", &oa, &ohf, &oh0, &ogh, &oga, &ogu, &ogh0, &layout_t_inner, &stream)) return NULL;
    UnpackedTensor a, hf, h0, gh, ga, gu, gh0;
    const cplx_tensor_desc_t *ph0 = NULL, *pgh0 = NULL;
    if (!unpack_tensor_arg(oa, 0, &a) ||
        !unpack_tensor_arg(ohf, 0, &hf) ||
        !unpack_optional(oh0, 0, &h0, &ph0) ||
        !unpack_tensor_arg(ogh, 0, &gh) ||
        !unpack_tensor_arg(oga, 0, &ga) ||
        !unpack_tensor_arg(ogu, 0, &gu) ||
        !unpack_optional(ogh0, 0, &gh0, &pgh0)) {
        release_unpacked(&a); release_unpacked(&hf); release_unpacked(&h0);
        release_unpacked(&gh); release_unpacked(&ga); release_unpacked(&gu); release_unpacked(&gh0);
        return NULL;
    }
    int32_t rc = cplx_diag_scan_bwd(&a.desc, &hf.desc, ph0, &gh.desc, &ga.desc, &gu.desc, pgh0, layout_t_inner, (void*)(uintptr_t)stream);
    release_unpacked(&a); release_unpacked(&hf); release_unpacked(&h0);
    release_unpacked(&gh); release_unpacked(&ga); release_unpacked(&gu); release_unpacked(&gh0);
    return check_rc(rc);
}

static PyObject* py_split_to_planar(PyObject* s, PyObject* args) {
    (void)s;
    PyObject *oz, *or_, *oi; unsigned long long stream = 0;
    if (!PyArg_ParseTuple(args, "OOOK", &oz, &or_, &oi, &stream)) return NULL;
    UnpackedTensor z, r, im;
    if (!unpack_tensor_arg(oz, 0, &z) ||
        !unpack_tensor_arg(or_, 1, &r) ||
        !unpack_tensor_arg(oi, 1, &im)) {
        release_unpacked(&z); release_unpacked(&r); release_unpacked(&im);
        return NULL;
    }
    int32_t rc = cplx_split_to_planar(&z.desc, &r.desc, &im.desc, (void*)(uintptr_t)stream);
    release_unpacked(&z); release_unpacked(&r); release_unpacked(&im);
    return check_rc(rc);
}

static PyObject* py_combine_4m(PyObject* s, PyObject* args) {
    (void)s;
    PyObject *o1, *o2, *o3, *o4, *ob, *oo; unsigned long long stream = 0;
    if (!PyArg_ParseTuple(args, "OOOOOOK", &o1, &o2, &o3, &o4, &ob, &oo, &stream)) return NULL;
    UnpackedTensor p1, p2, p3, p4, b, o;
    const cplx_tensor_desc_t* pb = NULL;
    if (!unpack_tensor_arg(o1, 1, &p1) ||
        !unpack_tensor_arg(o2, 1, &p2) ||
        !unpack_tensor_arg(o3, 1, &p3) ||
        !unpack_tensor_arg(o4, 1, &p4) ||
        !unpack_optional(ob, 0, &b, &pb) ||
        !unpack_tensor_arg(oo, 0, &o)) {
        release_unpacked(&p1); release_unpacked(&p2); release_unpacked(&p3);
        release_unpacked(&p4); release_unpacked(&b); release_unpacked(&o);
        return NULL;
    }
    int32_t rc = cplx_combine_4m(&p1.desc, &p2.desc, &p3.desc, &p4.desc, pb, &o.desc, (void*)(uintptr_t)stream);
    release_unpacked(&p1); release_unpacked(&p2); release_unpacked(&p3);
    release_unpacked(&p4); release_unpacked(&b); release_unpacked(&o);
    return check_rc(rc);
}

static PyObject* py_spectral_gather_2d(PyObject* s, PyObject* args) {
    (void)s; PyObject *ox, *oo; int m1 = 0, m2 = 0; unsigned long long stream = 0;
    if (!PyArg_ParseTuple(args, "OOiiK", &ox, &oo, &m1, &m2, &stream)) return NULL;
    UnpackedTensor x, o;
    if (!unpack_tensor_arg(ox, 0, &x) || !unpack_tensor_arg(oo, 0, &o)) {
        release_unpacked(&x); release_unpacked(&o); return NULL;
    }
    int32_t rc = cplx_spectral_gather_2d(&x.desc, &o.desc, m1, m2, (void*)(uintptr_t)stream);
    release_unpacked(&x); release_unpacked(&o);
    return check_rc(rc);
}

static PyObject* py_spectral_scatter_2d(PyObject* s, PyObject* args) {
    (void)s; PyObject *oi, *oo; int m1 = 0, m2 = 0; unsigned long long stream = 0;
    if (!PyArg_ParseTuple(args, "OOiiK", &oi, &oo, &m1, &m2, &stream)) return NULL;
    UnpackedTensor i, o;
    if (!unpack_tensor_arg(oi, 0, &i) || !unpack_tensor_arg(oo, 0, &o)) {
        release_unpacked(&i); release_unpacked(&o); return NULL;
    }
    int32_t rc = cplx_spectral_scatter_2d(&i.desc, &o.desc, m1, m2, (void*)(uintptr_t)stream);
    release_unpacked(&i); release_unpacked(&o);
    return check_rc(rc);
}

static PyObject* py_attn_abs_fwd(PyObject* s, PyObject* args) {
    (void)s; PyObject *oq, *ok, *ov, *oo; float scale = 1.0f; int causal = 0; unsigned long long stream = 0;
    if (!PyArg_ParseTuple(args, "OOOOfiK", &oq, &ok, &ov, &oo, &scale, &causal, &stream)) return NULL;
    UnpackedTensor q, k, v, o;
    if (!unpack_tensor_arg(oq, 0, &q) || !unpack_tensor_arg(ok, 0, &k) ||
        !unpack_tensor_arg(ov, 0, &v) || !unpack_tensor_arg(oo, 0, &o)) {
        release_unpacked(&q); release_unpacked(&k); release_unpacked(&v); release_unpacked(&o); return NULL;
    }
    int32_t rc = cplx_attn_abs_fwd(&q.desc, &k.desc, &v.desc, &o.desc, scale, causal, (void*)(uintptr_t)stream);
    release_unpacked(&q); release_unpacked(&k); release_unpacked(&v); release_unpacked(&o);
    return check_rc(rc);
}

static PyObject* py_attn_abs_fwd_lse(PyObject* s, PyObject* args) {
    (void)s; PyObject *oq, *ok, *ov, *oo, *olse; float scale = 1.0f; int flags = 0; unsigned long long stream = 0;
    if (!PyArg_ParseTuple(args, "OOOOOfiK", &oq, &ok, &ov, &oo, &olse, &scale, &flags, &stream)) return NULL;
    UnpackedTensor q, k, v, o, lse;
    const cplx_tensor_desc_t* plse = NULL;
    if (!unpack_tensor_arg(oq, 0, &q) || !unpack_tensor_arg(ok, 0, &k) ||
        !unpack_tensor_arg(ov, 0, &v) || !unpack_tensor_arg(oo, 0, &o) ||
        !unpack_optional(olse, 1, &lse, &plse)) {
        release_unpacked(&q); release_unpacked(&k); release_unpacked(&v); release_unpacked(&o); release_unpacked(&lse); return NULL;
    }
    int32_t rc = cplx_attn_abs_fwd_lse(&q.desc, &k.desc, &v.desc, &o.desc, plse, scale, flags, (void*)(uintptr_t)stream);
    release_unpacked(&q); release_unpacked(&k); release_unpacked(&v); release_unpacked(&o); release_unpacked(&lse);
    return check_rc(rc);
}

static PyObject* py_attn_abs_bwd(PyObject* s, PyObject* args) {
    (void)s; PyObject *oq, *ok, *ov, *oo, *olse, *ogo, *ogq, *ogk, *ogv;
    float scale = 1.0f; int flags = 0; unsigned long long stream = 0;
    if (!PyArg_ParseTuple(args, "OOOOOOOOOfiK", &oq, &ok, &ov, &oo, &olse, &ogo, &ogq, &ogk, &ogv, &scale, &flags, &stream)) return NULL;
    UnpackedTensor q, k, v, o, lse, go, gq, gk, gv;
    const cplx_tensor_desc_t *pgq = NULL, *pgk = NULL, *pgv = NULL;
    if (!unpack_tensor_arg(oq, 0, &q) || !unpack_tensor_arg(ok, 0, &k) || !unpack_tensor_arg(ov, 0, &v) ||
        !unpack_tensor_arg(oo, 0, &o) || !unpack_tensor_arg(olse, 1, &lse) || !unpack_tensor_arg(ogo, 0, &go) ||
        !unpack_optional(ogq, 0, &gq, &pgq) || !unpack_optional(ogk, 0, &gk, &pgk) || !unpack_optional(ogv, 0, &gv, &pgv)) {
        release_unpacked(&q); release_unpacked(&k); release_unpacked(&v); release_unpacked(&o);
        release_unpacked(&lse); release_unpacked(&go); release_unpacked(&gq); release_unpacked(&gk); release_unpacked(&gv);
        return NULL;
    }
    int32_t rc = cplx_attn_abs_bwd(&q.desc, &k.desc, &v.desc, &o.desc, &lse.desc, &go.desc, pgq, pgk, pgv, scale, flags, (void*)(uintptr_t)stream);
    release_unpacked(&q); release_unpacked(&k); release_unpacked(&v); release_unpacked(&o);
    release_unpacked(&lse); release_unpacked(&go); release_unpacked(&gq); release_unpacked(&gk); release_unpacked(&gv);
    return check_rc(rc);
}

static PyObject* py_cis(PyObject* s, PyObject* args) {
    (void)s; PyObject *oa, *oo; int cycles = 0, fast = 0; unsigned long long stream = 0;
    if (!PyArg_ParseTuple(args, "OOiiK", &oa, &oo, &cycles, &fast, &stream)) return NULL;
    UnpackedTensor a, o;
    if (!unpack_tensor_arg(oa, 1, &a) || !unpack_tensor_arg(oo, 0, &o)) {
        release_unpacked(&a); release_unpacked(&o); return NULL;
    }
    int32_t rc = cplx_cis(&a.desc, &o.desc, cycles, fast, (void*)(uintptr_t)stream);
    release_unpacked(&a); release_unpacked(&o);
    return check_rc(rc);
}

static PyObject* py_angular_spectrum_fwd(PyObject* s, PyObject* args) {
    (void)s; PyObject *ofi, *okx, *oky, *ofo; float k_w = 0.0f, z_d = 0.0f;
    int conj = 0, fast = 0; unsigned long long stream = 0;
    if (!PyArg_ParseTuple(args, "OOOOffiiK", &ofi, &okx, &oky, &ofo, &k_w, &z_d, &conj, &fast, &stream)) return NULL;
    UnpackedTensor fi, kx, ky, fo;
    if (!unpack_tensor_arg(ofi, 0, &fi) || !unpack_tensor_arg(okx, 1, &kx) ||
        !unpack_tensor_arg(oky, 1, &ky) || !unpack_tensor_arg(ofo, 0, &fo)) {
        release_unpacked(&fi); release_unpacked(&kx); release_unpacked(&ky); release_unpacked(&fo); return NULL;
    }
    int32_t rc = cplx_angular_spectrum_fwd(&fi.desc, &kx.desc, &ky.desc, &fo.desc, k_w, z_d, conj, fast, (void*)(uintptr_t)stream);
    release_unpacked(&fi); release_unpacked(&kx); release_unpacked(&ky); release_unpacked(&fo);
    return check_rc(rc);
}

static PyObject* py_greens_3d_fwd(PyObject* s, PyObject* args) {
    (void)s; PyObject *ot, *os_, *ow, *oo; float k_w = 0.0f, eps = 1e-6f;
    int fast = 0; unsigned long long stream = 0;
    if (!PyArg_ParseTuple(args, "OOOOffiK", &ot, &os_, &ow, &oo, &k_w, &eps, &fast, &stream)) return NULL;
    UnpackedTensor t, src, w, o;
    if (!unpack_tensor_arg(ot, 1, &t) || !unpack_tensor_arg(os_, 1, &src) ||
        !unpack_tensor_arg(ow, 0, &w) || !unpack_tensor_arg(oo, 0, &o)) {
        release_unpacked(&t); release_unpacked(&src); release_unpacked(&w); release_unpacked(&o); return NULL;
    }
    int32_t rc = cplx_greens_3d_fwd(&t.desc, &src.desc, &w.desc, &o.desc, k_w, eps, fast, (void*)(uintptr_t)stream);
    release_unpacked(&t); release_unpacked(&src); release_unpacked(&w); release_unpacked(&o);
    return check_rc(rc);
}

static PyObject* py_fhrr_bundle_norm(PyObject* s, PyObject* args) {
    (void)s; PyObject *os_, *oo; float eps = 1e-8f; unsigned long long stream = 0;
    if (!PyArg_ParseTuple(args, "OOfK", &os_, &oo, &eps, &stream)) return NULL;
    UnpackedTensor st, o;
    if (!unpack_tensor_arg(os_, 0, &st) || !unpack_tensor_arg(oo, 0, &o)) {
        release_unpacked(&st); release_unpacked(&o); return NULL;
    }
    int32_t rc = cplx_fhrr_bundle_norm(&st.desc, &o.desc, eps, (void*)(uintptr_t)stream);
    release_unpacked(&st); release_unpacked(&o);
    return check_rc(rc);
}

static PyObject* py_fhrr_multibind(PyObject* s, PyObject* args) {
    (void)s; PyObject *os_, *oo; unsigned long long stream = 0;
    if (!PyArg_ParseTuple(args, "OOK", &os_, &oo, &stream)) return NULL;
    UnpackedTensor st, o;
    if (!unpack_tensor_arg(os_, 0, &st) || !unpack_tensor_arg(oo, 0, &o)) {
        release_unpacked(&st); release_unpacked(&o); return NULL;
    }
    int32_t rc = cplx_fhrr_multibind(&st.desc, &o.desc, (void*)(uintptr_t)stream);
    release_unpacked(&st); release_unpacked(&o);
    return check_rc(rc);
}

static PyObject* py_fhrr_power(PyObject* s, PyObject* args) {
    (void)s; PyObject *oz, *oa, *oo; unsigned long long stream = 0;
    if (!PyArg_ParseTuple(args, "OOOK", &oz, &oa, &oo, &stream)) return NULL;
    UnpackedTensor z, a, o;
    if (!unpack_tensor_arg(oz, 0, &z) || !unpack_tensor_arg(oa, 1, &a) || !unpack_tensor_arg(oo, 0, &o)) {
        release_unpacked(&z); release_unpacked(&a); release_unpacked(&o); return NULL;
    }
    int32_t rc = cplx_fhrr_power(&z.desc, &a.desc, &o.desc, (void*)(uintptr_t)stream);
    release_unpacked(&z); release_unpacked(&a); release_unpacked(&o);
    return check_rc(rc);
}

static PyObject* py_row_norm(PyObject* s, PyObject* args) {
    (void)s; PyObject *ox, *oo; float eps = 1e-8f; unsigned long long stream = 0;
    if (!PyArg_ParseTuple(args, "OOfK", &ox, &oo, &eps, &stream)) return NULL;
    UnpackedTensor x, o;
    if (!unpack_tensor_arg(ox, 2, &x) || !unpack_tensor_arg(oo, 1, &o)) {
        release_unpacked(&x); release_unpacked(&o); return NULL;
    }
    int32_t rc = cplx_row_norm(&x.desc, &o.desc, eps, (void*)(uintptr_t)stream);
    release_unpacked(&x); release_unpacked(&o);
    return check_rc(rc);
}

static PyObject* py_mobius_eval(PyObject* s, PyObject* args) {
    (void)s; PyObject *oa, *ob, *oc, *od, *oz, *oo; unsigned long long stream = 0;
    if (!PyArg_ParseTuple(args, "OOOOOOK", &oa, &ob, &oc, &od, &oz, &oo, &stream)) return NULL;
    UnpackedTensor a, b, c, d, z, o;
    if (!unpack_tensor_arg(oa, 0, &a) || !unpack_tensor_arg(ob, 0, &b) ||
        !unpack_tensor_arg(oc, 0, &c) || !unpack_tensor_arg(od, 0, &d) ||
        !unpack_tensor_arg(oz, 0, &z) || !unpack_tensor_arg(oo, 0, &o)) {
        release_unpacked(&a); release_unpacked(&b); release_unpacked(&c);
        release_unpacked(&d); release_unpacked(&z); release_unpacked(&o); return NULL;
    }
    int32_t rc = cplx_mobius_eval(&a.desc, &b.desc, &c.desc, &d.desc, &z.desc, &o.desc, (void*)(uintptr_t)stream);
    release_unpacked(&a); release_unpacked(&b); release_unpacked(&c);
    release_unpacked(&d); release_unpacked(&z); release_unpacked(&o);
    return check_rc(rc);
}

static PyObject* py_poincare_add(PyObject* s, PyObject* args) {
    (void)s; PyObject *ou, *ov, *oo; float curv = 1.0f; unsigned long long stream = 0;
    if (!PyArg_ParseTuple(args, "OOOfK", &ou, &ov, &oo, &curv, &stream)) return NULL;
    UnpackedTensor u, v, o;
    if (!unpack_tensor_arg(ou, 0, &u) || !unpack_tensor_arg(ov, 0, &v) || !unpack_tensor_arg(oo, 0, &o)) {
        release_unpacked(&u); release_unpacked(&v); release_unpacked(&o); return NULL;
    }
    int32_t rc = cplx_poincare_add(&u.desc, &v.desc, &o.desc, curv, (void*)(uintptr_t)stream);
    release_unpacked(&u); release_unpacked(&v); release_unpacked(&o);
    return check_rc(rc);
}

static PyObject* py_poincare_dist_matrix(PyObject* s, PyObject* args) {
    (void)s; PyObject *ou, *ov, *oo; float curv = 1.0f; unsigned long long stream = 0;
    if (!PyArg_ParseTuple(args, "OOOfK", &ou, &ov, &oo, &curv, &stream)) return NULL;
    UnpackedTensor u, v, o;
    if (!unpack_tensor_arg(ou, 0, &u) || !unpack_tensor_arg(ov, 0, &v) || !unpack_tensor_arg(oo, 1, &o)) {
        release_unpacked(&u); release_unpacked(&v); release_unpacked(&o); return NULL;
    }
    int32_t rc = cplx_poincare_dist_matrix(&u.desc, &v.desc, &o.desc, curv, (void*)(uintptr_t)stream);
    release_unpacked(&u); release_unpacked(&v); release_unpacked(&o);
    return check_rc(rc);
}

static PyObject* py_fubini_study_cp1_matrix(PyObject* s, PyObject* args) {
    (void)s; PyObject *oz1, *oz2, *oo; unsigned long long stream = 0;
    if (!PyArg_ParseTuple(args, "OOOK", &oz1, &oz2, &oo, &stream)) return NULL;
    UnpackedTensor z1, z2, o;
    if (!unpack_tensor_arg(oz1, 0, &z1) || !unpack_tensor_arg(oz2, 0, &z2) || !unpack_tensor_arg(oo, 1, &o)) {
        release_unpacked(&z1); release_unpacked(&z2); release_unpacked(&o); return NULL;
    }
    int32_t rc = cplx_fubini_study_cp1_matrix(&z1.desc, &z2.desc, &o.desc, (void*)(uintptr_t)stream);
    release_unpacked(&z1); release_unpacked(&z2); release_unpacked(&o);
    return check_rc(rc);
}

static PyObject* py_quat_mul(PyObject* s, PyObject* args) {
    (void)s; PyObject *oq1, *oq2, *oo; unsigned long long stream = 0;
    if (!PyArg_ParseTuple(args, "OOOK", &oq1, &oq2, &oo, &stream)) return NULL;
    UnpackedTensor q1, q2, o;
    if (!unpack_tensor_arg(oq1, 1, &q1) || !unpack_tensor_arg(oq2, 1, &q2) || !unpack_tensor_arg(oo, 1, &o)) {
        release_unpacked(&q1); release_unpacked(&q2); release_unpacked(&o); return NULL;
    }
    int32_t rc = cplx_quat_mul(&q1.desc, &q2.desc, &o.desc, (void*)(uintptr_t)stream);
    release_unpacked(&q1); release_unpacked(&q2); release_unpacked(&o);
    return check_rc(rc);
}

static PyObject* py_quat_rotate(PyObject* s, PyObject* args) {
    (void)s; PyObject *oq, *ov, *oo; unsigned long long stream = 0;
    if (!PyArg_ParseTuple(args, "OOOK", &oq, &ov, &oo, &stream)) return NULL;
    UnpackedTensor q, v, o;
    if (!unpack_tensor_arg(oq, 1, &q) || !unpack_tensor_arg(ov, 1, &v) || !unpack_tensor_arg(oo, 1, &o)) {
        release_unpacked(&q); release_unpacked(&v); release_unpacked(&o); return NULL;
    }
    int32_t rc = cplx_quat_rotate(&q.desc, &v.desc, &o.desc, (void*)(uintptr_t)stream);
    release_unpacked(&q); release_unpacked(&v); release_unpacked(&o);
    return check_rc(rc);
}

static PyObject* py_quat_slerp(PyObject* s, PyObject* args) {
    (void)s; PyObject *oq0, *oq1, *ot, *oo; unsigned long long stream = 0;
    if (!PyArg_ParseTuple(args, "OOOOK", &oq0, &oq1, &ot, &oo, &stream)) return NULL;
    UnpackedTensor q0, q1, t, o;
    if (!unpack_tensor_arg(oq0, 1, &q0) || !unpack_tensor_arg(oq1, 1, &q1) ||
        !unpack_tensor_arg(ot, 1, &t) || !unpack_tensor_arg(oo, 1, &o)) {
        release_unpacked(&q0); release_unpacked(&q1); release_unpacked(&t); release_unpacked(&o); return NULL;
    }
    int32_t rc = cplx_quat_slerp(&q0.desc, &q1.desc, &t.desc, &o.desc, (void*)(uintptr_t)stream);
    release_unpacked(&q0); release_unpacked(&q1); release_unpacked(&t); release_unpacked(&o);
    return check_rc(rc);
}

static PyObject* py_split_mul(PyObject* s, PyObject* args) {
    (void)s; PyObject *oa, *ob, *oo; unsigned long long stream = 0;
    if (!PyArg_ParseTuple(args, "OOOK", &oa, &ob, &oo, &stream)) return NULL;
    UnpackedTensor a, b, o;
    if (!unpack_tensor_arg(oa, 1, &a) || !unpack_tensor_arg(ob, 1, &b) || !unpack_tensor_arg(oo, 1, &o)) {
        release_unpacked(&a); release_unpacked(&b); release_unpacked(&o); return NULL;
    }
    int32_t rc = cplx_split_mul(&a.desc, &b.desc, &o.desc, (void*)(uintptr_t)stream);
    release_unpacked(&a); release_unpacked(&b); release_unpacked(&o);
    return check_rc(rc);
}

static PyObject* py_split_exp(PyObject* s, PyObject* args) {
    (void)s; PyObject *oz, *oo; unsigned long long stream = 0;
    if (!PyArg_ParseTuple(args, "OOK", &oz, &oo, &stream)) return NULL;
    UnpackedTensor z, o;
    if (!unpack_tensor_arg(oz, 1, &z) || !unpack_tensor_arg(oo, 1, &o)) {
        release_unpacked(&z); release_unpacked(&o); return NULL;
    }
    int32_t rc = cplx_split_exp(&z.desc, &o.desc, (void*)(uintptr_t)stream);
    release_unpacked(&z); release_unpacked(&o);
    return check_rc(rc);
}

static PyObject* py_dual_complex_exp(PyObject* s, PyObject* args) {
    (void)s; PyObject *ov, *oe, *oov, *ooe; unsigned long long stream = 0;
    if (!PyArg_ParseTuple(args, "OOOOK", &ov, &oe, &oov, &ooe, &stream)) return NULL;
    UnpackedTensor v, e, ov_, oe_;
    if (!unpack_tensor_arg(ov, 0, &v) || !unpack_tensor_arg(oe, 0, &e) ||
        !unpack_tensor_arg(oov, 0, &ov_) || !unpack_tensor_arg(ooe, 0, &oe_)) {
        release_unpacked(&v); release_unpacked(&e); release_unpacked(&ov_); release_unpacked(&oe_); return NULL;
    }
    int32_t rc = cplx_dual_complex_exp(&v.desc, &e.desc, &ov_.desc, &oe_.desc, (void*)(uintptr_t)stream);
    release_unpacked(&v); release_unpacked(&e); release_unpacked(&ov_); release_unpacked(&oe_);
    return check_rc(rc);
}

static PyObject* py_split_gelu_fwd(PyObject* s, PyObject* args) {
    (void)s; PyObject *oz, *oo; unsigned long long stream = 0;
    if (!PyArg_ParseTuple(args, "OOK", &oz, &oo, &stream)) return NULL;
    UnpackedTensor z, o;
    if (!unpack_tensor_arg(oz, 0, &z) || !unpack_tensor_arg(oo, 0, &o)) {
        release_unpacked(&z); release_unpacked(&o); return NULL;
    }
    int32_t rc = cplx_split_gelu_fwd(&z.desc, &o.desc, (void*)(uintptr_t)stream);
    release_unpacked(&z); release_unpacked(&o);
    return check_rc(rc);
}

static PyObject* py_split_gelu_bwd(PyObject* s, PyObject* args) {
    (void)s; PyObject *og, *oz, *oo; unsigned long long stream = 0;
    if (!PyArg_ParseTuple(args, "OOOK", &og, &oz, &oo, &stream)) return NULL;
    UnpackedTensor g, z, o;
    if (!unpack_tensor_arg(og, 0, &g) || !unpack_tensor_arg(oz, 0, &z) || !unpack_tensor_arg(oo, 0, &o)) {
        release_unpacked(&g); release_unpacked(&z); release_unpacked(&o); return NULL;
    }
    int32_t rc = cplx_split_gelu_bwd(&g.desc, &z.desc, &o.desc, (void*)(uintptr_t)stream);
    release_unpacked(&g); release_unpacked(&z); release_unpacked(&o);
    return check_rc(rc);
}

static PyObject* py_mod_silu_fwd(PyObject* s, PyObject* args) {
    (void)s; PyObject *oz, *oo; float eps = 1e-12f; unsigned long long stream = 0;
    if (!PyArg_ParseTuple(args, "OOfK", &oz, &oo, &eps, &stream)) return NULL;
    UnpackedTensor z, o;
    if (!unpack_tensor_arg(oz, 0, &z) || !unpack_tensor_arg(oo, 0, &o)) {
        release_unpacked(&z); release_unpacked(&o); return NULL;
    }
    int32_t rc = cplx_mod_silu_fwd(&z.desc, &o.desc, eps, (void*)(uintptr_t)stream);
    release_unpacked(&z); release_unpacked(&o);
    return check_rc(rc);
}

static PyObject* py_mod_silu_bwd(PyObject* s, PyObject* args) {
    (void)s; PyObject *og, *oz, *oo; float eps = 1e-12f; unsigned long long stream = 0;
    if (!PyArg_ParseTuple(args, "OOOfK", &og, &oz, &oo, &eps, &stream)) return NULL;
    UnpackedTensor g, z, o;
    if (!unpack_tensor_arg(og, 0, &g) || !unpack_tensor_arg(oz, 0, &z) || !unpack_tensor_arg(oo, 0, &o)) {
        release_unpacked(&g); release_unpacked(&z); release_unpacked(&o); return NULL;
    }
    int32_t rc = cplx_mod_silu_bwd(&g.desc, &z.desc, &o.desc, eps, (void*)(uintptr_t)stream);
    release_unpacked(&g); release_unpacked(&z); release_unpacked(&o);
    return check_rc(rc);
}

static PyObject* py_mod_tanh_fwd(PyObject* s, PyObject* args) {
    (void)s; PyObject *oz, *oo; unsigned long long stream = 0;
    if (!PyArg_ParseTuple(args, "OOK", &oz, &oo, &stream)) return NULL;
    UnpackedTensor z, o;
    if (!unpack_tensor_arg(oz, 0, &z) || !unpack_tensor_arg(oo, 0, &o)) {
        release_unpacked(&z); release_unpacked(&o); return NULL;
    }
    int32_t rc = cplx_mod_tanh_fwd(&z.desc, &o.desc, (void*)(uintptr_t)stream);
    release_unpacked(&z); release_unpacked(&o);
    return check_rc(rc);
}

static PyObject* py_mod_tanh_bwd(PyObject* s, PyObject* args) {
    (void)s; PyObject *og, *oz, *oo; unsigned long long stream = 0;
    if (!PyArg_ParseTuple(args, "OOOK", &og, &oz, &oo, &stream)) return NULL;
    UnpackedTensor g, z, o;
    if (!unpack_tensor_arg(og, 0, &g) || !unpack_tensor_arg(oz, 0, &z) || !unpack_tensor_arg(oo, 0, &o)) {
        release_unpacked(&g); release_unpacked(&z); release_unpacked(&o); return NULL;
    }
    int32_t rc = cplx_mod_tanh_bwd(&g.desc, &z.desc, &o.desc, (void*)(uintptr_t)stream);
    release_unpacked(&g); release_unpacked(&z); release_unpacked(&o);
    return check_rc(rc);
}

static PyObject* py_mod_swiglu_fwd(PyObject* s, PyObject* args) {
    (void)s; PyObject *og, *ov, *oo; float eps = 1e-12f; unsigned long long stream = 0;
    if (!PyArg_ParseTuple(args, "OOOfK", &og, &ov, &oo, &eps, &stream)) return NULL;
    UnpackedTensor g, v, o;
    if (!unpack_tensor_arg(og, 0, &g) || !unpack_tensor_arg(ov, 0, &v) || !unpack_tensor_arg(oo, 0, &o)) {
        release_unpacked(&g); release_unpacked(&v); release_unpacked(&o); return NULL;
    }
    int32_t rc = cplx_mod_swiglu_fwd(&g.desc, &v.desc, &o.desc, eps, (void*)(uintptr_t)stream);
    release_unpacked(&g); release_unpacked(&v); release_unpacked(&o);
    return check_rc(rc);
}

static PyObject* py_mod_swiglu_bwd(PyObject* s, PyObject* args) {
    (void)s; PyObject *ogo, *og, *ov, *ogg, *ogv; float eps = 1e-12f; unsigned long long stream = 0;
    if (!PyArg_ParseTuple(args, "OOOOOfK", &ogo, &og, &ov, &ogg, &ogv, &eps, &stream)) return NULL;
    UnpackedTensor go, g, v, gg, gv;
    const cplx_tensor_desc_t *pgg = NULL, *pgv = NULL;
    if (!unpack_tensor_arg(ogo, 0, &go) || !unpack_tensor_arg(og, 0, &g) || !unpack_tensor_arg(ov, 0, &v) ||
        !unpack_optional(ogg, 0, &gg, &pgg) || !unpack_optional(ogv, 0, &gv, &pgv)) {
        release_unpacked(&go); release_unpacked(&g); release_unpacked(&v); release_unpacked(&gg); release_unpacked(&gv);
        return NULL;
    }
    int32_t rc = cplx_mod_swiglu_bwd(&go.desc, &g.desc, &v.desc, pgg, pgv, eps, (void*)(uintptr_t)stream);
    release_unpacked(&go); release_unpacked(&g); release_unpacked(&v); release_unpacked(&gg); release_unpacked(&gv);
    return check_rc(rc);
}

static PyObject* py_dropout_fwd(PyObject* s, PyObject* args) {
    (void)s; PyObject *oz, *oo; float p = 0.5f; unsigned long long seed = 0, stream = 0; long long stride = 1;
    if (!PyArg_ParseTuple(args, "OOfKLK", &oz, &oo, &p, &seed, &stride, &stream)) return NULL;
    UnpackedTensor z, o;
    if (!unpack_tensor_arg(oz, 0, &z) || !unpack_tensor_arg(oo, 0, &o)) {
        release_unpacked(&z); release_unpacked(&o); return NULL;
    }
    int32_t rc = cplx_dropout_fwd(&z.desc, &o.desc, p, (uint64_t)seed, (int64_t)stride, (void*)(uintptr_t)stream);
    release_unpacked(&z); release_unpacked(&o);
    return check_rc(rc);
}

static PyObject* py_dropout_bwd(PyObject* s, PyObject* args) {
    (void)s; PyObject *og, *oo; float p = 0.5f; unsigned long long seed = 0, stream = 0; long long stride = 1;
    if (!PyArg_ParseTuple(args, "OOfKLK", &og, &oo, &p, &seed, &stride, &stream)) return NULL;
    UnpackedTensor g, o;
    if (!unpack_tensor_arg(og, 0, &g) || !unpack_tensor_arg(oo, 0, &o)) {
        release_unpacked(&g); release_unpacked(&o); return NULL;
    }
    int32_t rc = cplx_dropout_bwd(&g.desc, &o.desc, p, (uint64_t)seed, (int64_t)stride, (void*)(uintptr_t)stream);
    release_unpacked(&g); release_unpacked(&o);
    return check_rc(rc);
}

static PyObject* py_softmax_fwd(PyObject* s, PyObject* args) {
    (void)s; PyObject *oz, *oo; float tau = 1.0f, eps = 1e-12f; int phase = 1; unsigned long long stream = 0;
    if (!PyArg_ParseTuple(args, "OOfifK", &oz, &oo, &tau, &phase, &eps, &stream)) return NULL;
    UnpackedTensor z, o;
    if (!unpack_tensor_arg(oz, 0, &z) || !unpack_tensor_arg(oo, 2, &o)) {
        release_unpacked(&z); release_unpacked(&o); return NULL;
    }
    int32_t rc = cplx_softmax_fwd(&z.desc, &o.desc, tau, phase, eps, (void*)(uintptr_t)stream);
    release_unpacked(&z); release_unpacked(&o);
    return check_rc(rc);
}

static PyObject* py_softmax_bwd(PyObject* s, PyObject* args) {
    (void)s; PyObject *ogo, *oz, *ofw, *ogz; float tau = 1.0f, eps = 1e-12f; int phase = 1; unsigned long long stream = 0;
    if (!PyArg_ParseTuple(args, "OOOOfifK", &ogo, &oz, &ofw, &ogz, &tau, &phase, &eps, &stream)) return NULL;
    UnpackedTensor go, z, fw, gz;
    if (!unpack_tensor_arg(ogo, 2, &go) || !unpack_tensor_arg(oz, 0, &z) ||
        !unpack_tensor_arg(ofw, 2, &fw) || !unpack_tensor_arg(ogz, 0, &gz)) {
        release_unpacked(&go); release_unpacked(&z); release_unpacked(&fw); release_unpacked(&gz); return NULL;
    }
    int32_t rc = cplx_softmax_bwd(&go.desc, &z.desc, &fw.desc, &gz.desc, tau, phase, eps, (void*)(uintptr_t)stream);
    release_unpacked(&go); release_unpacked(&z); release_unpacked(&fw); release_unpacked(&gz);
    return check_rc(rc);
}

static PyObject* py_mod_maxpool2d_fwd(PyObject* s, PyObject* args) {
    (void)s; PyObject *oi, *oo, *oidx; int kH=0, kW=0, sH=0, sW=0, pH=0, pW=0; unsigned long long stream = 0;
    if (!PyArg_ParseTuple(args, "OOOiiiiiiK", &oi, &oo, &oidx, &kH, &kW, &sH, &sW, &pH, &pW, &stream)) return NULL;
    UnpackedTensor in, o, idx;
    if (!unpack_tensor_arg(oi, 0, &in) || !unpack_tensor_arg(oo, 0, &o) || !unpack_tensor_arg(oidx, 3, &idx)) {
        release_unpacked(&in); release_unpacked(&o); release_unpacked(&idx); return NULL;
    }
    int32_t rc = cplx_mod_maxpool2d_fwd(&in.desc, &o.desc, &idx.desc, kH, kW, sH, sW, pH, pW, (void*)(uintptr_t)stream);
    release_unpacked(&in); release_unpacked(&o); release_unpacked(&idx);
    return check_rc(rc);
}

static PyObject* py_mod_maxpool2d_bwd(PyObject* s, PyObject* args) {
    (void)s; PyObject *ogo, *oidx, *ogi; unsigned long long stream = 0;
    if (!PyArg_ParseTuple(args, "OOOK", &ogo, &oidx, &ogi, &stream)) return NULL;
    UnpackedTensor go, idx, gi;
    if (!unpack_tensor_arg(ogo, 0, &go) || !unpack_tensor_arg(oidx, 3, &idx) || !unpack_tensor_arg(ogi, 0, &gi)) {
        release_unpacked(&go); release_unpacked(&idx); release_unpacked(&gi); return NULL;
    }
    int32_t rc = cplx_mod_maxpool2d_bwd(&go.desc, &idx.desc, &gi.desc, (void*)(uintptr_t)stream);
    release_unpacked(&go); release_unpacked(&idx); release_unpacked(&gi);
    return check_rc(rc);
}

static PyObject* py_avgpool2d_fwd(PyObject* s, PyObject* args) {
    (void)s; PyObject *oi, *oo; int kH=0, kW=0, sH=0, sW=0, pH=0, pW=0, cip=1; unsigned long long stream = 0;
    if (!PyArg_ParseTuple(args, "OOiiiiiiiK", &oi, &oo, &kH, &kW, &sH, &sW, &pH, &pW, &cip, &stream)) return NULL;
    UnpackedTensor in, o;
    if (!unpack_tensor_arg(oi, 0, &in) || !unpack_tensor_arg(oo, 0, &o)) {
        release_unpacked(&in); release_unpacked(&o); return NULL;
    }
    int32_t rc = cplx_avgpool2d_fwd(&in.desc, &o.desc, kH, kW, sH, sW, pH, pW, cip, (void*)(uintptr_t)stream);
    release_unpacked(&in); release_unpacked(&o);
    return check_rc(rc);
}

static PyObject* py_avgpool2d_bwd(PyObject* s, PyObject* args) {
    (void)s; PyObject *ogo, *ogi; int kH=0, kW=0, sH=0, sW=0, pH=0, pW=0, cip=1; unsigned long long stream = 0;
    if (!PyArg_ParseTuple(args, "OOiiiiiiiK", &ogo, &ogi, &kH, &kW, &sH, &sW, &pH, &pW, &cip, &stream)) return NULL;
    UnpackedTensor go, gi;
    if (!unpack_tensor_arg(ogo, 0, &go) || !unpack_tensor_arg(ogi, 0, &gi)) {
        release_unpacked(&go); release_unpacked(&gi); return NULL;
    }
    int32_t rc = cplx_avgpool2d_bwd(&go.desc, &gi.desc, kH, kW, sH, sW, pH, pW, cip, (void*)(uintptr_t)stream);
    release_unpacked(&go); release_unpacked(&gi);
    return check_rc(rc);
}

static PyObject* py_batch_norm_fwd(PyObject* s, PyObject* args) {
    (void)s; PyObject *ox, *og, *ob, *oo, *orm, *orc, *osm, *osw; int tr=0; float mom=0.1f, eps=1e-5f; unsigned long long stream=0;
    if (!PyArg_ParseTuple(args, "OOOOOOOOiffK", &ox, &og, &ob, &oo, &orm, &orc, &osm, &osw, &tr, &mom, &eps, &stream)) return NULL;
    UnpackedTensor x, g, b, o, rm, rc_, sm, sw;
    const cplx_tensor_desc_t *pg=NULL, *pb=NULL, *prm=NULL, *prc=NULL, *psm=NULL, *psw=NULL;
    if (!unpack_tensor_arg(ox, 0, &x) || !unpack_optional(og, 1, &g, &pg) || !unpack_optional(ob, 0, &b, &pb) ||
        !unpack_tensor_arg(oo, 0, &o) || !unpack_optional(orm, 0, &rm, &prm) || !unpack_optional(orc, 1, &rc_, &prc) ||
        !unpack_optional(osm, 0, &sm, &psm) || !unpack_optional(osw, 1, &sw, &psw)) {
        release_unpacked(&x); release_unpacked(&g); release_unpacked(&b); release_unpacked(&o);
        release_unpacked(&rm); release_unpacked(&rc_); release_unpacked(&sm); release_unpacked(&sw); return NULL;
    }
    int32_t res = cplx_batch_norm_fwd(&x.desc, pg, pb, &o.desc, prm, prc, psm, psw, tr, mom, eps, (void*)(uintptr_t)stream);
    release_unpacked(&x); release_unpacked(&g); release_unpacked(&b); release_unpacked(&o);
    release_unpacked(&rm); release_unpacked(&rc_); release_unpacked(&sm); release_unpacked(&sw);
    return check_rc(res);
}

static PyObject* py_batch_norm_bwd(PyObject* s, PyObject* args) {
    (void)s; PyObject *ogo, *ox, *om, *ow, *og, *ogx, *ogg, *ogb; unsigned long long stream=0;
    if (!PyArg_ParseTuple(args, "OOOOOOOOK", &ogo, &ox, &om, &ow, &og, &ogx, &ogg, &ogb, &stream)) return NULL;
    UnpackedTensor go, x, m, w, g, gx, gg, gb;
    const cplx_tensor_desc_t *pg=NULL, *pgg=NULL, *pgb=NULL;
    if (!unpack_tensor_arg(ogo, 0, &go) || !unpack_tensor_arg(ox, 0, &x) ||
        !unpack_tensor_arg(om, 0, &m) || !unpack_tensor_arg(ow, 1, &w) ||
        !unpack_optional(og, 1, &g, &pg) || !unpack_tensor_arg(ogx, 0, &gx) ||
        !unpack_optional(ogg, 1, &gg, &pgg) || !unpack_optional(ogb, 0, &gb, &pgb)) {
        release_unpacked(&go); release_unpacked(&x); release_unpacked(&m); release_unpacked(&w);
        release_unpacked(&g); release_unpacked(&gx); release_unpacked(&gg); release_unpacked(&gb); return NULL;
    }
    int32_t res = cplx_batch_norm_bwd(&go.desc, &x.desc, &m.desc, &w.desc, pg, &gx.desc, pgg, pgb, (void*)(uintptr_t)stream);
    release_unpacked(&go); release_unpacked(&x); release_unpacked(&m); release_unpacked(&w);
    release_unpacked(&g); release_unpacked(&gx); release_unpacked(&gg); release_unpacked(&gb);
    return check_rc(res);
}

static PyObject* py_group_norm_fwd(PyObject* s, PyObject* args) {
    (void)s; PyObject *ox, *og, *ob, *oo, *osm, *osw; int ng=1; float eps=1e-5f; unsigned long long stream=0;
    if (!PyArg_ParseTuple(args, "OOOOOOifK", &ox, &og, &ob, &oo, &osm, &osw, &ng, &eps, &stream)) return NULL;
    UnpackedTensor x, g, b, o, sm, sw;
    const cplx_tensor_desc_t *pg=NULL, *pb=NULL, *psm=NULL, *psw=NULL;
    if (!unpack_tensor_arg(ox, 0, &x) || !unpack_optional(og, 1, &g, &pg) || !unpack_optional(ob, 0, &b, &pb) ||
        !unpack_tensor_arg(oo, 0, &o) || !unpack_optional(osm, 0, &sm, &psm) || !unpack_optional(osw, 1, &sw, &psw)) {
        release_unpacked(&x); release_unpacked(&g); release_unpacked(&b); release_unpacked(&o);
        release_unpacked(&sm); release_unpacked(&sw); return NULL;
    }
    int32_t res = cplx_group_norm_fwd(&x.desc, pg, pb, &o.desc, psm, psw, ng, eps, (void*)(uintptr_t)stream);
    release_unpacked(&x); release_unpacked(&g); release_unpacked(&b); release_unpacked(&o);
    release_unpacked(&sm); release_unpacked(&sw);
    return check_rc(res);
}

static PyObject* py_group_norm_bwd(PyObject* s, PyObject* args) {
    (void)s; PyObject *ogo, *ox, *om, *ow, *og, *ogx, *ogg, *ogb; int ng=1; unsigned long long stream=0;
    if (!PyArg_ParseTuple(args, "OOOOOOOOiK", &ogo, &ox, &om, &ow, &og, &ogx, &ogg, &ogb, &ng, &stream)) return NULL;
    UnpackedTensor go, x, m, w, g, gx, gg, gb;
    const cplx_tensor_desc_t *pg=NULL, *pgg=NULL, *pgb=NULL;
    if (!unpack_tensor_arg(ogo, 0, &go) || !unpack_tensor_arg(ox, 0, &x) ||
        !unpack_tensor_arg(om, 0, &m) || !unpack_tensor_arg(ow, 1, &w) ||
        !unpack_optional(og, 1, &g, &pg) || !unpack_tensor_arg(ogx, 0, &gx) ||
        !unpack_optional(ogg, 1, &gg, &pgg) || !unpack_optional(ogb, 0, &gb, &pgb)) {
        release_unpacked(&go); release_unpacked(&x); release_unpacked(&m); release_unpacked(&w);
        release_unpacked(&g); release_unpacked(&gx); release_unpacked(&gg); release_unpacked(&gb); return NULL;
    }
    int32_t res = cplx_group_norm_bwd(&go.desc, &x.desc, &m.desc, &w.desc, pg, &gx.desc, pgg, pgb, ng, (void*)(uintptr_t)stream);
    release_unpacked(&go); release_unpacked(&x); release_unpacked(&m); release_unpacked(&w);
    release_unpacked(&g); release_unpacked(&gx); release_unpacked(&gg); release_unpacked(&gb);
    return check_rc(res);
}

static PyObject* py_split_3m(PyObject* s, PyObject* args) {
    (void)s; PyObject *oz, *or_, *oi, *os_; int conj=0; unsigned long long stream=0;
    if (!PyArg_ParseTuple(args, "OOOOiK", &oz, &or_, &oi, &os_, &conj, &stream)) return NULL;
    UnpackedTensor z, r, i, sm;
    if (!unpack_tensor_arg(oz, 0, &z) || !unpack_tensor_arg(or_, 1, &r) ||
        !unpack_tensor_arg(oi, 1, &i) || !unpack_tensor_arg(os_, 1, &sm)) {
        release_unpacked(&z); release_unpacked(&r); release_unpacked(&i); release_unpacked(&sm); return NULL;
    }
    int32_t rc = cplx_split_3m(&z.desc, &r.desc, &i.desc, &sm.desc, conj, (void*)(uintptr_t)stream);
    release_unpacked(&z); release_unpacked(&r); release_unpacked(&i); release_unpacked(&sm);
    return check_rc(rc);
}

static PyObject* py_combine_3m(PyObject* s, PyObject* args) {
    (void)s; PyObject *o1, *o2, *o3, *ob, *oo; unsigned long long stream=0;
    if (!PyArg_ParseTuple(args, "OOOOOK", &o1, &o2, &o3, &ob, &oo, &stream)) return NULL;
    UnpackedTensor p1, p2, p3, b, o;
    const cplx_tensor_desc_t* pb = NULL;
    if (!unpack_tensor_arg(o1, 1, &p1) || !unpack_tensor_arg(o2, 1, &p2) || !unpack_tensor_arg(o3, 1, &p3) ||
        !unpack_optional(ob, 0, &b, &pb) || !unpack_tensor_arg(oo, 0, &o)) {
        release_unpacked(&p1); release_unpacked(&p2); release_unpacked(&p3);
        release_unpacked(&b); release_unpacked(&o); return NULL;
    }
    int32_t rc = cplx_combine_3m(&p1.desc, &p2.desc, &p3.desc, pb, &o.desc, (void*)(uintptr_t)stream);
    release_unpacked(&p1); release_unpacked(&p2); release_unpacked(&p3);
    release_unpacked(&b); release_unpacked(&o);
    return check_rc(rc);
}

static PyObject* py_nufft2d_interp(PyObject* s, PyObject* args) {
    (void)s; PyObject *og, *ot, *oo; int wj=4; float beta=11.4f; unsigned long long stream=0;
    if (!PyArg_ParseTuple(args, "OOOifK", &og, &ot, &oo, &wj, &beta, &stream)) return NULL;
    UnpackedTensor g, t, o;
    if (!unpack_tensor_arg(og, 0, &g) || !unpack_tensor_arg(ot, 1, &t) || !unpack_tensor_arg(oo, 0, &o)) {
        release_unpacked(&g); release_unpacked(&t); release_unpacked(&o); return NULL;
    }
    int32_t rc = cplx_nufft2d_interp(&g.desc, &t.desc, &o.desc, wj, beta, (void*)(uintptr_t)stream);
    release_unpacked(&g); release_unpacked(&t); release_unpacked(&o);
    return check_rc(rc);
}

static PyObject* py_nufft2d_spread(PyObject* s, PyObject* args) {
    (void)s; PyObject *ov, *ot, *og; int wj=4; float beta=11.4f; unsigned long long stream=0;
    if (!PyArg_ParseTuple(args, "OOOifK", &ov, &ot, &og, &wj, &beta, &stream)) return NULL;
    UnpackedTensor v, t, g;
    if (!unpack_tensor_arg(ov, 0, &v) || !unpack_tensor_arg(ot, 1, &t) || !unpack_tensor_arg(og, 0, &g)) {
        release_unpacked(&v); release_unpacked(&t); release_unpacked(&g); return NULL;
    }
    int32_t rc = cplx_nufft2d_spread(&v.desc, &t.desc, &g.desc, wj, beta, (void*)(uintptr_t)stream);
    release_unpacked(&v); release_unpacked(&t); release_unpacked(&g);
    return check_rc(rc);
}

static PyObject* py_sar_bp_2d(PyObject* s, PyObject* args) {
    (void)s; PyObject *op, *oa, *or_, *oo; float r0=0.0f, dr=1.0f, k2=1.0f; int fast=0; unsigned long long stream=0;
    if (!PyArg_ParseTuple(args, "OOOOfffiK", &op, &oa, &or_, &oo, &r0, &dr, &k2, &fast, &stream)) return NULL;
    UnpackedTensor p, a, rp, o;
    if (!unpack_tensor_arg(op, 1, &p) || !unpack_tensor_arg(oa, 1, &a) ||
        !unpack_tensor_arg(or_, 0, &rp) || !unpack_tensor_arg(oo, 0, &o)) {
        release_unpacked(&p); release_unpacked(&a); release_unpacked(&rp); release_unpacked(&o); return NULL;
    }
    int32_t rc = cplx_sar_bp_2d(&p.desc, &a.desc, &rp.desc, &o.desc, r0, dr, k2, fast, (void*)(uintptr_t)stream);
    release_unpacked(&p); release_unpacked(&a); release_unpacked(&rp); release_unpacked(&o);
    return check_rc(rc);
}

static PyObject* py_hermitian_gram_solve(PyObject* s, PyObject* args) {
    (void)s; PyObject *oh, *oy, *oo; float alpha=1e-3f; unsigned long long stream=0;
    if (!PyArg_ParseTuple(args, "OOOfK", &oh, &oy, &oo, &alpha, &stream)) return NULL;
    UnpackedTensor H, y, o;
    if (!unpack_tensor_arg(oh, 0, &H) || !unpack_tensor_arg(oy, 0, &y) || !unpack_tensor_arg(oo, 0, &o)) {
        release_unpacked(&H); release_unpacked(&y); release_unpacked(&o); return NULL;
    }
    int32_t rc = cplx_hermitian_gram_solve(&H.desc, &y.desc, &o.desc, alpha, (void*)(uintptr_t)stream);
    release_unpacked(&H); release_unpacked(&y); release_unpacked(&o);
    return check_rc(rc);
}

static PyObject* py_rf_memory_poly_fwd(PyObject* s, PyObject* args) {
    (void)s; PyObject *ox, *oc, *oo; unsigned long long stream=0;
    if (!PyArg_ParseTuple(args, "OOOK", &ox, &oc, &oo, &stream)) return NULL;
    UnpackedTensor x, c, o;
    if (!unpack_tensor_arg(ox, 0, &x) || !unpack_tensor_arg(oc, 0, &c) || !unpack_tensor_arg(oo, 0, &o)) {
        release_unpacked(&x); release_unpacked(&c); release_unpacked(&o); return NULL;
    }
    int32_t rc = cplx_rf_memory_poly_fwd(&x.desc, &c.desc, &o.desc, (void*)(uintptr_t)stream);
    release_unpacked(&x); release_unpacked(&c); release_unpacked(&o);
    return check_rc(rc);
}

static PyObject* py_rf_memory_poly_bwd(PyObject* s, PyObject* args) {
    (void)s; PyObject *ogo, *ox, *oc, *ogx, *ogc; unsigned long long stream=0;
    if (!PyArg_ParseTuple(args, "OOOOOK", &ogo, &ox, &oc, &ogx, &ogc, &stream)) return NULL;
    UnpackedTensor go, x, c, gx, gc;
    const cplx_tensor_desc_t *pgx=NULL, *pgc=NULL;
    if (!unpack_tensor_arg(ogo, 0, &go) || !unpack_tensor_arg(ox, 0, &x) || !unpack_tensor_arg(oc, 0, &c) ||
        !unpack_optional(ogx, 0, &gx, &pgx) || !unpack_optional(ogc, 0, &gc, &pgc)) {
        release_unpacked(&go); release_unpacked(&x); release_unpacked(&c);
        release_unpacked(&gx); release_unpacked(&gc); return NULL;
    }
    int32_t rc = cplx_rf_memory_poly_bwd(&go.desc, &x.desc, &c.desc, pgx, pgc, (void*)(uintptr_t)stream);
    release_unpacked(&go); release_unpacked(&x); release_unpacked(&c);
    release_unpacked(&gx); release_unpacked(&gc);
    return check_rc(rc);
}

static PyObject* py_quantum_gate_1q(PyObject* s, PyObject* args) {
    (void)s; PyObject *osi, *oso, *ou; int nq=1, tq=0; unsigned long long stream=0;
    if (!PyArg_ParseTuple(args, "OOOiiK", &osi, &oso, &ou, &nq, &tq, &stream)) return NULL;
    UnpackedTensor si, so, u;
    if (!unpack_tensor_arg(osi, 0, &si) || !unpack_tensor_arg(oso, 0, &so) || !unpack_tensor_arg(ou, 0, &u)) {
        release_unpacked(&si); release_unpacked(&so); release_unpacked(&u); return NULL;
    }
    int32_t rc = cplx_quantum_gate_1q(&si.desc, &so.desc, &u.desc, nq, tq, (void*)(uintptr_t)stream);
    release_unpacked(&si); release_unpacked(&so); release_unpacked(&u);
    return check_rc(rc);
}

static PyObject* py_quantum_gate_2q(PyObject* s, PyObject* args) {
    (void)s; PyObject *osi, *oso, *ou; int nq=2, q0=0, q1=1; unsigned long long stream=0;
    if (!PyArg_ParseTuple(args, "OOOiiiK", &osi, &oso, &ou, &nq, &q0, &q1, &stream)) return NULL;
    UnpackedTensor si, so, u;
    if (!unpack_tensor_arg(osi, 0, &si) || !unpack_tensor_arg(oso, 0, &so) || !unpack_tensor_arg(ou, 0, &u)) {
        release_unpacked(&si); release_unpacked(&so); release_unpacked(&u); return NULL;
    }
    int32_t rc = cplx_quantum_gate_2q(&si.desc, &so.desc, &u.desc, nq, q0, q1, (void*)(uintptr_t)stream);
    release_unpacked(&si); release_unpacked(&so); release_unpacked(&u);
    return check_rc(rc);
}

static PyObject* py_quantum_pauli_exp(PyObject* s, PyObject* args) {
    (void)s; PyObject *osv, *oo; unsigned long long zm=0, xm=0, stream=0; int yc=0;
    if (!PyArg_ParseTuple(args, "OOKKiK", &osv, &oo, &zm, &xm, &yc, &stream)) return NULL;
    UnpackedTensor sv, o;
    if (!unpack_tensor_arg(osv, 0, &sv) || !unpack_tensor_arg(oo, 1, &o)) {
        release_unpacked(&sv); release_unpacked(&o); return NULL;
    }
    int32_t rc = cplx_quantum_pauli_exp(&sv.desc, &o.desc, (uint64_t)zm, (uint64_t)xm, yc, (void*)(uintptr_t)stream);
    release_unpacked(&sv); release_unpacked(&o);
    return check_rc(rc);
}

static PyObject* py_deep_filter_2d_fwd(PyObject* s, PyObject* args) {
    (void)s; PyObject *ox, *ow, *oo; int kt=1, kf=1, ct=0; unsigned long long stream=0;
    if (!PyArg_ParseTuple(args, "OOOiiiK", &ox, &ow, &oo, &kt, &kf, &ct, &stream)) return NULL;
    UnpackedTensor x, w, o;
    if (!unpack_tensor_arg(ox, 0, &x) || !unpack_tensor_arg(ow, 0, &w) || !unpack_tensor_arg(oo, 0, &o)) {
        release_unpacked(&x); release_unpacked(&w); release_unpacked(&o); return NULL;
    }
    int32_t rc = cplx_deep_filter_2d_fwd(&x.desc, &w.desc, &o.desc, kt, kf, ct, (void*)(uintptr_t)stream);
    release_unpacked(&x); release_unpacked(&w); release_unpacked(&o);
    return check_rc(rc);
}

static PyObject* py_deep_filter_2d_bwd(PyObject* s, PyObject* args) {
    (void)s; PyObject *ogo, *ox, *ow, *ogx, *ogw; int kt=1, kf=1, ct=0; unsigned long long stream=0;
    if (!PyArg_ParseTuple(args, "OOOOOiiiK", &ogo, &ox, &ow, &ogx, &ogw, &kt, &kf, &ct, &stream)) return NULL;
    UnpackedTensor go, x, w, gx, gw;
    const cplx_tensor_desc_t *pgx=NULL, *pgw=NULL;
    if (!unpack_tensor_arg(ogo, 0, &go) || !unpack_tensor_arg(ox, 0, &x) || !unpack_tensor_arg(ow, 0, &w) ||
        !unpack_optional(ogx, 0, &gx, &pgx) || !unpack_optional(ogw, 0, &gw, &pgw)) {
        release_unpacked(&go); release_unpacked(&x); release_unpacked(&w);
        release_unpacked(&gx); release_unpacked(&gw); return NULL;
    }
    int32_t rc = cplx_deep_filter_2d_bwd(&go.desc, &x.desc, &w.desc, pgx, pgw, kt, kf, ct, (void*)(uintptr_t)stream);
    release_unpacked(&go); release_unpacked(&x); release_unpacked(&w);
    release_unpacked(&gx); release_unpacked(&gw);
    return check_rc(rc);
}

static PyObject* py_nufft3d_interp(PyObject* s, PyObject* args) {
    (void)s; PyObject *og, *ot, *oo; int J = 4; float beta = 1.0f; unsigned long long stream = 0;
    if (!PyArg_ParseTuple(args, "OOOifK", &og, &ot, &oo, &J, &beta, &stream)) return NULL;
    UnpackedTensor g, t, o;
    if (!unpack_tensor_arg(og, 0, &g) || !unpack_tensor_arg(ot, 1, &t) || !unpack_tensor_arg(oo, 0, &o)) {
        release_unpacked(&g); release_unpacked(&t); release_unpacked(&o); return NULL;
    }
    int32_t rc = cplx_nufft3d_interp(&g.desc, &t.desc, &o.desc, J, beta, (void*)(uintptr_t)stream);
    release_unpacked(&g); release_unpacked(&t); release_unpacked(&o);
    return check_rc(rc);
}

static PyObject* py_nufft3d_spread(PyObject* s, PyObject* args) {
    (void)s; PyObject *ov, *ot, *oo; int J = 4; float beta = 1.0f; unsigned long long stream = 0;
    if (!PyArg_ParseTuple(args, "OOOifK", &ov, &ot, &oo, &J, &beta, &stream)) return NULL;
    UnpackedTensor v, t, o;
    if (!unpack_tensor_arg(ov, 0, &v) || !unpack_tensor_arg(ot, 1, &t) || !unpack_tensor_arg(oo, 0, &o)) {
        release_unpacked(&v); release_unpacked(&t); release_unpacked(&o); return NULL;
    }
    int32_t rc = cplx_nufft3d_spread(&v.desc, &t.desc, &o.desc, J, beta, (void*)(uintptr_t)stream);
    release_unpacked(&v); release_unpacked(&t); release_unpacked(&o);
    return check_rc(rc);
}

static PyObject* py_hermitian_eigh(PyObject* s, PyObject* args) {
    (void)s; PyObject *oa, *ow, *ov; int max_sweeps = 15; unsigned long long stream = 0;
    if (!PyArg_ParseTuple(args, "OOOiK", &oa, &ow, &ov, &max_sweeps, &stream)) return NULL;
    UnpackedTensor a, w, v;
    if (!unpack_tensor_arg(oa, 0, &a) || !unpack_tensor_arg(ow, 1, &w) || !unpack_tensor_arg(ov, 0, &v)) {
        release_unpacked(&a); release_unpacked(&w); release_unpacked(&v); return NULL;
    }
    int32_t rc = cplx_hermitian_eigh(&a.desc, &w.desc, &v.desc, max_sweeps, (void*)(uintptr_t)stream);
    release_unpacked(&a); release_unpacked(&w); release_unpacked(&v);
    return check_rc(rc);
}

static PyObject* py_polar_quantize(PyObject* s, PyObject* args) {
    (void)s; PyObject *oz, *oc, *os_; int gsz = 64, mode = 0; unsigned long long stream = 0;
    if (!PyArg_ParseTuple(args, "OOOiiK", &oz, &oc, &os_, &gsz, &mode, &stream)) return NULL;
    UnpackedTensor z, c, sc;
    if (!unpack_tensor_arg(oz, 0, &z) || !unpack_tensor_arg(oc, 4, &c) || !unpack_tensor_arg(os_, 1, &sc)) {
        release_unpacked(&z); release_unpacked(&c); release_unpacked(&sc); return NULL;
    }
    int32_t rc = cplx_polar_quantize(&z.desc, &c.desc, &sc.desc, gsz, mode, (void*)(uintptr_t)stream);
    release_unpacked(&z); release_unpacked(&c); release_unpacked(&sc);
    return check_rc(rc);
}

static PyObject* py_polar_dequantize(PyObject* s, PyObject* args) {
    (void)s; PyObject *oc, *os_, *oz; int gsz = 64, mode = 0; unsigned long long stream = 0;
    if (!PyArg_ParseTuple(args, "OOOiiK", &oc, &os_, &oz, &gsz, &mode, &stream)) return NULL;
    UnpackedTensor c, sc, z;
    if (!unpack_tensor_arg(oc, 4, &c) || !unpack_tensor_arg(os_, 1, &sc) || !unpack_tensor_arg(oz, 0, &z)) {
        release_unpacked(&c); release_unpacked(&sc); release_unpacked(&z); return NULL;
    }
    int32_t rc = cplx_polar_dequantize(&c.desc, &sc.desc, &z.desc, gsz, mode, (void*)(uintptr_t)stream);
    release_unpacked(&c); release_unpacked(&sc); release_unpacked(&z);
    return check_rc(rc);
}

static PyObject* py_spectral_filter_1d_fused(PyObject* s, PyObject* args) {
    (void)s; PyObject *ox, *oh, *oo; unsigned long long stream = 0;
    if (!PyArg_ParseTuple(args, "OOOK", &ox, &oh, &oo, &stream)) return NULL;
    UnpackedTensor x, h, o;
    if (!unpack_tensor_arg(ox, 0, &x) || !unpack_tensor_arg(oh, 0, &h) || !unpack_tensor_arg(oo, 0, &o)) {
        release_unpacked(&x); release_unpacked(&h); release_unpacked(&o); return NULL;
    }
    int32_t rc = cplx_spectral_filter_1d_fused(&x.desc, &h.desc, &o.desc, (void*)(uintptr_t)stream);
    release_unpacked(&x); release_unpacked(&h); release_unpacked(&o);
    return check_rc(rc);
}

static PyObject* py_ozaki_mod_encode(PyObject* s, PyObject* args) {
    (void)s; PyObject *ox, *oe, *om; int axis = 0, beta = 53; unsigned long long stream = 0;
    if (!PyArg_ParseTuple(args, "OOOiiK", &ox, &oe, &om, &axis, &beta, &stream)) return NULL;
    UnpackedTensor x, e, m;
    if (!unpack_tensor_arg(ox, 1, &x) || !unpack_tensor_arg(oe, 3, &e) || !unpack_tensor_arg(om, 5, &m)) {
        release_unpacked(&x); release_unpacked(&e); release_unpacked(&m); return NULL;
    }
    int32_t rc = cplx_ozaki_mod_encode(&x.desc, &e.desc, &m.desc, axis, beta, (void*)(uintptr_t)stream);
    release_unpacked(&x); release_unpacked(&e); release_unpacked(&m);
    return check_rc(rc);
}

static PyObject* py_ozaki_crt_decode(PyObject* s, PyObject* args) {
    (void)s; PyObject *op, *oea, *oeb, *oo; int beta = 53; unsigned long long stream = 0;
    if (!PyArg_ParseTuple(args, "OOOOiK", &op, &oea, &oeb, &oo, &beta, &stream)) return NULL;
    UnpackedTensor p, ea, eb, o;
    if (!unpack_tensor_arg(op, 3, &p) || !unpack_tensor_arg(oea, 3, &ea) ||
        !unpack_tensor_arg(oeb, 3, &eb) || !unpack_tensor_arg(oo, 1, &o)) {
        release_unpacked(&p); release_unpacked(&ea); release_unpacked(&eb); release_unpacked(&o); return NULL;
    }
    int32_t rc = cplx_ozaki_crt_decode(&p.desc, &ea.desc, &eb.desc, &o.desc, beta, (void*)(uintptr_t)stream);
    release_unpacked(&p); release_unpacked(&ea); release_unpacked(&eb); release_unpacked(&o);
    return check_rc(rc);
}

static PyObject* py_nufft2d_es_interp_smem(PyObject* s, PyObject* args) {
    (void)s; PyObject *og, *ot, *opo, *obo, *oo; int J = 4, th = 16, tw = 16; float beta = 9.2f; unsigned long long stream = 0;
    if (!PyArg_ParseTuple(args, "OOOOOifiiK", &og, &ot, &opo, &obo, &oo, &J, &beta, &th, &tw, &stream)) return NULL;
    UnpackedTensor g, t, po, bo, o;
    if (!unpack_tensor_arg(og, 0, &g) || !unpack_tensor_arg(ot, 1, &t) ||
        !unpack_tensor_arg(opo, 3, &po) || !unpack_tensor_arg(obo, 3, &bo) || !unpack_tensor_arg(oo, 0, &o)) {
        release_unpacked(&g); release_unpacked(&t); release_unpacked(&po); release_unpacked(&bo); release_unpacked(&o); return NULL;
    }
    int32_t rc = cplx_nufft2d_es_interp_smem(&g.desc, &t.desc, &po.desc, &bo.desc, &o.desc, J, beta, th, tw, (void*)(uintptr_t)stream);
    release_unpacked(&g); release_unpacked(&t); release_unpacked(&po); release_unpacked(&bo); release_unpacked(&o);
    return check_rc(rc);
}

static PyObject* py_nufft2d_es_spread_smem(PyObject* s, PyObject* args) {
    (void)s; PyObject *ov, *ot, *opo, *obo, *oo; int J = 4, th = 16, tw = 16; float beta = 9.2f; unsigned long long stream = 0;
    if (!PyArg_ParseTuple(args, "OOOOOifiiK", &ov, &ot, &opo, &obo, &oo, &J, &beta, &th, &tw, &stream)) return NULL;
    UnpackedTensor v, t, po, bo, o;
    if (!unpack_tensor_arg(ov, 0, &v) || !unpack_tensor_arg(ot, 1, &t) ||
        !unpack_tensor_arg(opo, 3, &po) || !unpack_tensor_arg(obo, 3, &bo) || !unpack_tensor_arg(oo, 0, &o)) {
        release_unpacked(&v); release_unpacked(&t); release_unpacked(&po); release_unpacked(&bo); release_unpacked(&o); return NULL;
    }
    int32_t rc = cplx_nufft2d_es_spread_smem(&v.desc, &t.desc, &po.desc, &bo.desc, &o.desc, J, beta, th, tw, (void*)(uintptr_t)stream);
    release_unpacked(&v); release_unpacked(&t); release_unpacked(&po); release_unpacked(&bo); release_unpacked(&o);
    return check_rc(rc);
}

static PyObject* py_nufft3d_es_interp_smem(PyObject* s, PyObject* args) {
    (void)s; PyObject *og, *ot, *opo, *obo, *oo; int J = 4, td = 8, th = 8, tw = 8; float beta = 9.2f; unsigned long long stream = 0;
    if (!PyArg_ParseTuple(args, "OOOOOifiiiK", &og, &ot, &opo, &obo, &oo, &J, &beta, &td, &th, &tw, &stream)) return NULL;
    UnpackedTensor g = {0}, t = {0}, po = {0}, bo = {0}, o = {0};
    if (!unpack_tensor_arg(og, 0, &g) || !unpack_tensor_arg(ot, 1, &t) ||
        !unpack_tensor_arg(opo, 3, &po) || !unpack_tensor_arg(obo, 3, &bo) || !unpack_tensor_arg(oo, 0, &o)) {
        release_unpacked(&g); release_unpacked(&t); release_unpacked(&po); release_unpacked(&bo); release_unpacked(&o); return NULL;
    }
    int32_t rc = cplx_nufft3d_es_interp_smem(&g.desc, &t.desc, &po.desc, &bo.desc, &o.desc, J, beta, td, th, tw, (void*)(uintptr_t)stream);
    release_unpacked(&g); release_unpacked(&t); release_unpacked(&po); release_unpacked(&bo); release_unpacked(&o);
    return check_rc(rc);
}

static PyObject* py_nufft3d_es_spread_smem(PyObject* s, PyObject* args) {
    (void)s; PyObject *ov, *ot, *opo, *obo, *oo; int J = 4, td = 8, th = 8, tw = 8; float beta = 9.2f; unsigned long long stream = 0;
    if (!PyArg_ParseTuple(args, "OOOOOifiiiK", &ov, &ot, &opo, &obo, &oo, &J, &beta, &td, &th, &tw, &stream)) return NULL;
    UnpackedTensor v = {0}, t = {0}, po = {0}, bo = {0}, o = {0};
    if (!unpack_tensor_arg(ov, 0, &v) || !unpack_tensor_arg(ot, 1, &t) ||
        !unpack_tensor_arg(opo, 3, &po) || !unpack_tensor_arg(obo, 3, &bo) || !unpack_tensor_arg(oo, 0, &o)) {
        release_unpacked(&v); release_unpacked(&t); release_unpacked(&po); release_unpacked(&bo); release_unpacked(&o); return NULL;
    }
    int32_t rc = cplx_nufft3d_es_spread_smem(&v.desc, &t.desc, &po.desc, &bo.desc, &o.desc, J, beta, td, th, tw, (void*)(uintptr_t)stream);
    release_unpacked(&v); release_unpacked(&t); release_unpacked(&po); release_unpacked(&bo); release_unpacked(&o);
    return check_rc(rc);
}

static PyObject* py_adamw_step(PyObject* s, PyObject* args) {
    (void)s;
    PyObject *op, *og, *om, *ov;
    float lr = 1e-3f, beta1 = 0.9f, beta2 = 0.999f, eps = 1e-8f, wd = 0.0f, step_size = 1e-3f, inv_bc2 = 1.0f;
    int pe = 1;
    unsigned long long stream = 0;
    if (!PyArg_ParseTuple(args, "OOOOfffffffiK", &op, &og, &om, &ov,
                          &lr, &beta1, &beta2, &eps, &wd, &step_size, &inv_bc2, &pe, &stream)) return NULL;
    UnpackedTensor p = {0}, g = {0}, m = {0}, v = {0};
    if (!unpack_tensor_arg(op, 0, &p) || !unpack_tensor_arg(og, 0, &g) ||
        !unpack_tensor_arg(om, 1, &m) || !unpack_tensor_arg(ov, 1, &v)) {
        release_unpacked(&p); release_unpacked(&g); release_unpacked(&m); release_unpacked(&v); return NULL;
    }
    int32_t rc = cplx_adamw_step(&p.desc, &g.desc, &m.desc, &v.desc,
                                 lr, beta1, beta2, eps, wd, step_size, inv_bc2, pe, (void*)(uintptr_t)stream);
    release_unpacked(&p); release_unpacked(&g); release_unpacked(&m); release_unpacked(&v);
    return check_rc(rc);
}

static PyObject* py_adamw_step_multi(PyObject* s, PyObject* args) {
    (void)s;
    PyObject *seq_p, *seq_g, *seq_m, *seq_v;
    float lr = 1e-3f, beta1 = 0.9f, beta2 = 0.999f, eps = 1e-8f, wd = 0.0f, step_size = 1e-3f, inv_bc2 = 1.0f;
    int pe = 1;
    unsigned long long stream = 0;
    if (!PyArg_ParseTuple(args, "OOOOfffffffiK", &seq_p, &seq_g, &seq_m, &seq_v,
                          &lr, &beta1, &beta2, &eps, &wd, &step_size, &inv_bc2, &pe, &stream)) return NULL;
    Py_ssize_t n = PySequence_Size(seq_p);
    if (n < 0) return NULL;
    if (PySequence_Size(seq_g) != n || PySequence_Size(seq_m) != n || PySequence_Size(seq_v) != n) {
        PyErr_SetString(PyExc_ValueError, "adamw_step_multi sequences must have identical lengths");
        return NULL;
    }
    if (n == 0) Py_RETURN_NONE;

    UnpackedTensor* up = (UnpackedTensor*)PyMem_Calloc((size_t)n, sizeof(UnpackedTensor));
    UnpackedTensor* ug = (UnpackedTensor*)PyMem_Calloc((size_t)n, sizeof(UnpackedTensor));
    UnpackedTensor* um = (UnpackedTensor*)PyMem_Calloc((size_t)n, sizeof(UnpackedTensor));
    UnpackedTensor* uv = (UnpackedTensor*)PyMem_Calloc((size_t)n, sizeof(UnpackedTensor));
    const cplx_tensor_desc_t** dp = (const cplx_tensor_desc_t**)PyMem_Malloc((size_t)n * sizeof(cplx_tensor_desc_t*));
    const cplx_tensor_desc_t** dg = (const cplx_tensor_desc_t**)PyMem_Malloc((size_t)n * sizeof(cplx_tensor_desc_t*));
    const cplx_tensor_desc_t** dm = (const cplx_tensor_desc_t**)PyMem_Malloc((size_t)n * sizeof(cplx_tensor_desc_t*));
    const cplx_tensor_desc_t** dv = (const cplx_tensor_desc_t**)PyMem_Malloc((size_t)n * sizeof(cplx_tensor_desc_t*));
    if (!up || !ug || !um || !uv || !dp || !dg || !dm || !dv) {
        PyMem_Free(up); PyMem_Free(ug); PyMem_Free(um); PyMem_Free(uv);
        PyMem_Free(dp); PyMem_Free(dg); PyMem_Free(dm); PyMem_Free(dv);
        return PyErr_NoMemory();
    }

    int ok = 1;
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject* ip = PySequence_GetItem(seq_p, i);
        PyObject* ig = PySequence_GetItem(seq_g, i);
        PyObject* im = PySequence_GetItem(seq_m, i);
        PyObject* iv = PySequence_GetItem(seq_v, i);
        if (!ip || !ig || !im || !iv ||
            !unpack_tensor_arg(ip, 0, &up[i]) || !unpack_tensor_arg(ig, 0, &ug[i]) ||
            !unpack_tensor_arg(im, 1, &um[i]) || !unpack_tensor_arg(iv, 1, &uv[i])) {
            Py_XDECREF(ip); Py_XDECREF(ig); Py_XDECREF(im); Py_XDECREF(iv);
            ok = 0;
            break;
        }
        Py_DECREF(ip); Py_DECREF(ig); Py_DECREF(im); Py_DECREF(iv);
        dp[i] = &up[i].desc;
        dg[i] = &ug[i].desc;
        dm[i] = &um[i].desc;
        dv[i] = &uv[i].desc;
    }

    int32_t rc = 0;
    if (ok) {
        rc = cplx_adamw_step_multi((int32_t)n, dp, dg, dm, dv,
                                   lr, beta1, beta2, eps, wd, step_size, inv_bc2, pe, (void*)(uintptr_t)stream);
    }

    for (Py_ssize_t i = 0; i < n; ++i) {
        release_unpacked(&up[i]); release_unpacked(&ug[i]);
        release_unpacked(&um[i]); release_unpacked(&uv[i]);
    }
    PyMem_Free(up); PyMem_Free(ug); PyMem_Free(um); PyMem_Free(uv);
    PyMem_Free(dp); PyMem_Free(dg); PyMem_Free(dm); PyMem_Free(dv);
    if (!ok) return NULL;
    return check_rc(rc);
}

static PyObject* py_depthwise_conv1d_fwd(PyObject* s, PyObject* args) {
    (void)s;
    PyObject *ox, *ow, *ob, *oo;
    int stride = 1, padding = 0, dilation = 1;
    unsigned long long stream = 0;
    if (!PyArg_ParseTuple(args, "OOOOiiiK", &ox, &ow, &ob, &oo, &stride, &padding, &dilation, &stream)) return NULL;
    UnpackedTensor x = {0}, w = {0}, b = {0}, o = {0};
    const cplx_tensor_desc_t* pb = NULL;
    if (!unpack_tensor_arg(ox, 0, &x) || !unpack_tensor_arg(ow, 0, &w) ||
        !unpack_optional(ob, 0, &b, &pb) || !unpack_tensor_arg(oo, 0, &o)) {
        release_unpacked(&x); release_unpacked(&w); release_unpacked(&b); release_unpacked(&o); return NULL;
    }
    int32_t rc = cplx_depthwise_conv1d_fwd(&x.desc, &w.desc, pb, &o.desc, stride, padding, dilation, (void*)(uintptr_t)stream);
    release_unpacked(&x); release_unpacked(&w); release_unpacked(&b); release_unpacked(&o);
    return check_rc(rc);
}

static PyObject* py_depthwise_conv1d_bwd(PyObject* s, PyObject* args) {
    (void)s;
    PyObject *ogo, *ox, *ow, *ogx, *ogw, *ogb;
    int stride = 1, padding = 0, dilation = 1;
    unsigned long long stream = 0;
    if (!PyArg_ParseTuple(args, "OOOOOOiiiK", &ogo, &ox, &ow, &ogx, &ogw, &ogb, &stride, &padding, &dilation, &stream)) return NULL;
    UnpackedTensor go = {0}, x = {0}, w = {0}, gx = {0}, gw = {0}, gb = {0};
    const cplx_tensor_desc_t *pgx = NULL, *pgw = NULL, *pgb = NULL;
    if (!unpack_tensor_arg(ogo, 0, &go) || !unpack_tensor_arg(ox, 0, &x) || !unpack_tensor_arg(ow, 0, &w) ||
        !unpack_optional(ogx, 0, &gx, &pgx) || !unpack_optional(ogw, 0, &gw, &pgw) || !unpack_optional(ogb, 0, &gb, &pgb)) {
        release_unpacked(&go); release_unpacked(&x); release_unpacked(&w);
        release_unpacked(&gx); release_unpacked(&gw); release_unpacked(&gb); return NULL;
    }
    int32_t rc = cplx_depthwise_conv1d_bwd(&go.desc, &x.desc, &w.desc, pgx, pgw, pgb, stride, padding, dilation, (void*)(uintptr_t)stream);
    release_unpacked(&go); release_unpacked(&x); release_unpacked(&w);
    release_unpacked(&gx); release_unpacked(&gw); release_unpacked(&gb);
    return check_rc(rc);
}

static PyObject* py_selective_scan_fwd(PyObject* s, PyObject* args) {
    (void)s;
    PyObject *or_, *odt, *oi, *obo, *ov, *oh0, *oo;
    float r_min = 0.05f, r_max = 0.995f, theta_scale = 1.5707963f;
    unsigned long long stream = 0;
    if (!PyArg_ParseTuple(args, "OOOOOOOfffK", &or_, &odt, &oi, &obo, &ov, &oh0, &oo,
                          &r_min, &r_max, &theta_scale, &stream)) return NULL;
    UnpackedTensor rr = {0}, dt = {0}, ir = {0}, bo = {0}, vin = {0}, h0 = {0}, o = {0};
    const cplx_tensor_desc_t* ph0 = NULL;
    if (!unpack_tensor_arg(or_, 1, &rr) || !unpack_tensor_arg(odt, 1, &dt) || !unpack_tensor_arg(oi, 1, &ir) ||
        !unpack_tensor_arg(obo, 1, &bo) || !unpack_tensor_arg(ov, 0, &vin) ||
        !unpack_optional(oh0, 0, &h0, &ph0) || !unpack_tensor_arg(oo, 0, &o)) {
        release_unpacked(&rr); release_unpacked(&dt); release_unpacked(&ir); release_unpacked(&bo);
        release_unpacked(&vin); release_unpacked(&h0); release_unpacked(&o); return NULL;
    }
    int32_t rc = cplx_selective_scan_fwd(&rr.desc, &dt.desc, &ir.desc, &bo.desc, &vin.desc, ph0, &o.desc,
                                         r_min, r_max, theta_scale, (void*)(uintptr_t)stream);
    release_unpacked(&rr); release_unpacked(&dt); release_unpacked(&ir); release_unpacked(&bo);
    release_unpacked(&vin); release_unpacked(&h0); release_unpacked(&o);
    return check_rc(rc);
}

static PyObject* py_selective_scan_bwd(PyObject* s, PyObject* args) {
    (void)s;
    PyObject *or_, *odt, *oi, *obo, *ov, *ohf, *oh0, *ogh;
    PyObject *ogr, *ogdt, *ogi, *ogbo, *ogv, *ogh0;
    float r_min = 0.05f, r_max = 0.995f, theta_scale = 1.5707963f;
    unsigned long long stream = 0;
    if (!PyArg_ParseTuple(args, "OOOOOOOOOOOOOOfffK",
                          &or_, &odt, &oi, &obo, &ov, &ohf, &oh0, &ogh,
                          &ogr, &ogdt, &ogi, &ogbo, &ogv, &ogh0,
                          &r_min, &r_max, &theta_scale, &stream)) return NULL;
    UnpackedTensor rr = {0}, dt = {0}, ir = {0}, bo = {0}, vin = {0}, hf = {0}, h0 = {0}, gh = {0};
    UnpackedTensor gr = {0}, gdt = {0}, gi = {0}, gbo = {0}, gv = {0}, gh0 = {0};
    const cplx_tensor_desc_t *ph0 = NULL, *pgbo = NULL, *pgh0 = NULL;
    if (!unpack_tensor_arg(or_, 1, &rr) || !unpack_tensor_arg(odt, 1, &dt) || !unpack_tensor_arg(oi, 1, &ir) ||
        !unpack_tensor_arg(obo, 1, &bo) || !unpack_tensor_arg(ov, 0, &vin) || !unpack_tensor_arg(ohf, 0, &hf) ||
        !unpack_optional(oh0, 0, &h0, &ph0) || !unpack_tensor_arg(ogh, 0, &gh) ||
        !unpack_tensor_arg(ogr, 1, &gr) || !unpack_tensor_arg(ogdt, 1, &gdt) || !unpack_tensor_arg(ogi, 1, &gi) ||
        !unpack_optional(ogbo, 1, &gbo, &pgbo) || !unpack_tensor_arg(ogv, 0, &gv) || !unpack_optional(ogh0, 0, &gh0, &pgh0)) {
        release_unpacked(&rr); release_unpacked(&dt); release_unpacked(&ir); release_unpacked(&bo);
        release_unpacked(&vin); release_unpacked(&hf); release_unpacked(&h0); release_unpacked(&gh);
        release_unpacked(&gr); release_unpacked(&gdt); release_unpacked(&gi); release_unpacked(&gbo);
        release_unpacked(&gv); release_unpacked(&gh0); return NULL;
    }
    int32_t rc = cplx_selective_scan_bwd(&rr.desc, &dt.desc, &ir.desc, &bo.desc, &vin.desc, &hf.desc, ph0, &gh.desc,
                                         &gr.desc, &gdt.desc, &gi.desc, pgbo, &gv.desc, pgh0,
                                         r_min, r_max, theta_scale, (void*)(uintptr_t)stream);
    release_unpacked(&rr); release_unpacked(&dt); release_unpacked(&ir); release_unpacked(&bo);
    release_unpacked(&vin); release_unpacked(&hf); release_unpacked(&h0); release_unpacked(&gh);
    release_unpacked(&gr); release_unpacked(&gdt); release_unpacked(&gi); release_unpacked(&gbo);
    release_unpacked(&gv); release_unpacked(&gh0);
    return check_rc(rc);
}

static PyMethodDef methods[] = {
    {"modrelu_fwd", py_modrelu_fwd, METH_VARARGS, NULL},
    {"modrelu_bwd", py_modrelu_bwd, METH_VARARGS, NULL},
    {"cardioid_fwd", py_cardioid_fwd, METH_VARARGS, NULL},
    {"cardioid_bwd", py_cardioid_bwd, METH_VARARGS, NULL},
    {"zrelu_fwd", py_zrelu_fwd, METH_VARARGS, NULL},
    {"zrelu_bwd", py_zrelu_bwd, METH_VARARGS, NULL},
    {"crelu_fwd", py_crelu_fwd, METH_VARARGS, NULL},
    {"crelu_bwd", py_crelu_bwd, METH_VARARGS, NULL},
    {"rotary_fwd", py_rotary_fwd, METH_VARARGS, NULL},
    {"rotary_bwd", py_rotary_bwd, METH_VARARGS, NULL},
    {"layernorm_fwd", py_layernorm_fwd, METH_VARARGS, NULL},
    {"layernorm_bwd", py_layernorm_bwd, METH_VARARGS, NULL},
    {"rmsnorm_fwd", py_rmsnorm_fwd, METH_VARARGS, NULL},
    {"rmsnorm_bwd", py_rmsnorm_bwd, METH_VARARGS, NULL},
    {"diag_scan_fwd", py_diag_scan_fwd, METH_VARARGS, NULL},
    {"diag_scan_bwd", py_diag_scan_bwd, METH_VARARGS, NULL},
    {"split_to_planar", py_split_to_planar, METH_VARARGS, NULL},
    {"combine_4m", py_combine_4m, METH_VARARGS, NULL},
    {"spectral_gather_2d", py_spectral_gather_2d, METH_VARARGS, NULL},
    {"spectral_scatter_2d", py_spectral_scatter_2d, METH_VARARGS, NULL},
    {"attn_abs_fwd", py_attn_abs_fwd, METH_VARARGS, NULL},
    {"attn_abs_fwd_lse", py_attn_abs_fwd_lse, METH_VARARGS, NULL},
    {"attn_abs_bwd", py_attn_abs_bwd, METH_VARARGS, NULL},
    {"cis", py_cis, METH_VARARGS, NULL},
    {"angular_spectrum_fwd", py_angular_spectrum_fwd, METH_VARARGS, NULL},
    {"greens_3d_fwd", py_greens_3d_fwd, METH_VARARGS, NULL},
    {"fhrr_bundle_norm", py_fhrr_bundle_norm, METH_VARARGS, NULL},
    {"fhrr_multibind", py_fhrr_multibind, METH_VARARGS, NULL},
    {"fhrr_power", py_fhrr_power, METH_VARARGS, NULL},
    {"row_norm", py_row_norm, METH_VARARGS, NULL},
    {"mobius_eval", py_mobius_eval, METH_VARARGS, NULL},
    {"poincare_add", py_poincare_add, METH_VARARGS, NULL},
    {"poincare_dist_matrix", py_poincare_dist_matrix, METH_VARARGS, NULL},
    {"fubini_study_cp1_matrix", py_fubini_study_cp1_matrix, METH_VARARGS, NULL},
    {"quat_mul", py_quat_mul, METH_VARARGS, NULL},
    {"quat_rotate", py_quat_rotate, METH_VARARGS, NULL},
    {"quat_slerp", py_quat_slerp, METH_VARARGS, NULL},
    {"split_mul", py_split_mul, METH_VARARGS, NULL},
    {"split_exp", py_split_exp, METH_VARARGS, NULL},
    {"dual_complex_exp", py_dual_complex_exp, METH_VARARGS, NULL},
    {"split_gelu_fwd", py_split_gelu_fwd, METH_VARARGS, NULL},
    {"split_gelu_bwd", py_split_gelu_bwd, METH_VARARGS, NULL},
    {"mod_silu_fwd", py_mod_silu_fwd, METH_VARARGS, NULL},
    {"mod_silu_bwd", py_mod_silu_bwd, METH_VARARGS, NULL},
    {"mod_tanh_fwd", py_mod_tanh_fwd, METH_VARARGS, NULL},
    {"mod_tanh_bwd", py_mod_tanh_bwd, METH_VARARGS, NULL},
    {"mod_swiglu_fwd", py_mod_swiglu_fwd, METH_VARARGS, NULL},
    {"mod_swiglu_bwd", py_mod_swiglu_bwd, METH_VARARGS, NULL},
    {"dropout_fwd", py_dropout_fwd, METH_VARARGS, NULL},
    {"dropout_bwd", py_dropout_bwd, METH_VARARGS, NULL},
    {"softmax_fwd", py_softmax_fwd, METH_VARARGS, NULL},
    {"softmax_bwd", py_softmax_bwd, METH_VARARGS, NULL},
    {"mod_maxpool2d_fwd", py_mod_maxpool2d_fwd, METH_VARARGS, NULL},
    {"mod_maxpool2d_bwd", py_mod_maxpool2d_bwd, METH_VARARGS, NULL},
    {"avgpool2d_fwd", py_avgpool2d_fwd, METH_VARARGS, NULL},
    {"avgpool2d_bwd", py_avgpool2d_bwd, METH_VARARGS, NULL},
    {"batch_norm_fwd", py_batch_norm_fwd, METH_VARARGS, NULL},
    {"batch_norm_bwd", py_batch_norm_bwd, METH_VARARGS, NULL},
    {"group_norm_fwd", py_group_norm_fwd, METH_VARARGS, NULL},
    {"group_norm_bwd", py_group_norm_bwd, METH_VARARGS, NULL},
    {"split_3m", py_split_3m, METH_VARARGS, NULL},
    {"combine_3m", py_combine_3m, METH_VARARGS, NULL},
    {"nufft2d_interp", py_nufft2d_interp, METH_VARARGS, NULL},
    {"nufft2d_spread", py_nufft2d_spread, METH_VARARGS, NULL},
    {"sar_bp_2d", py_sar_bp_2d, METH_VARARGS, NULL},
    {"hermitian_gram_solve", py_hermitian_gram_solve, METH_VARARGS, NULL},
    {"rf_memory_poly_fwd", py_rf_memory_poly_fwd, METH_VARARGS, NULL},
    {"rf_memory_poly_bwd", py_rf_memory_poly_bwd, METH_VARARGS, NULL},
    {"quantum_gate_1q", py_quantum_gate_1q, METH_VARARGS, NULL},
    {"quantum_gate_2q", py_quantum_gate_2q, METH_VARARGS, NULL},
    {"quantum_pauli_exp", py_quantum_pauli_exp, METH_VARARGS, NULL},
    {"deep_filter_2d_fwd", py_deep_filter_2d_fwd, METH_VARARGS, NULL},
    {"deep_filter_2d_bwd", py_deep_filter_2d_bwd, METH_VARARGS, NULL},
    {"nufft3d_interp", py_nufft3d_interp, METH_VARARGS, NULL},
    {"nufft3d_spread", py_nufft3d_spread, METH_VARARGS, NULL},
    {"hermitian_eigh", py_hermitian_eigh, METH_VARARGS, NULL},
    {"polar_quantize", py_polar_quantize, METH_VARARGS, NULL},
    {"polar_dequantize", py_polar_dequantize, METH_VARARGS, NULL},
    {"spectral_filter_1d_fused", py_spectral_filter_1d_fused, METH_VARARGS, NULL},
    {"ozaki_mod_encode", py_ozaki_mod_encode, METH_VARARGS, NULL},
    {"ozaki_crt_decode", py_ozaki_crt_decode, METH_VARARGS, NULL},
    {"nufft2d_es_interp_smem", py_nufft2d_es_interp_smem, METH_VARARGS, NULL},
    {"nufft2d_es_spread_smem", py_nufft2d_es_spread_smem, METH_VARARGS, NULL},
    {"nufft3d_es_interp_smem", py_nufft3d_es_interp_smem, METH_VARARGS, NULL},
    {"nufft3d_es_spread_smem", py_nufft3d_es_spread_smem, METH_VARARGS, NULL},
    {"adamw_step", py_adamw_step, METH_VARARGS, NULL},
    {"adamw_step_multi", py_adamw_step_multi, METH_VARARGS, NULL},
    {"depthwise_conv1d_fwd", py_depthwise_conv1d_fwd, METH_VARARGS, NULL},
    {"depthwise_conv1d_bwd", py_depthwise_conv1d_bwd, METH_VARARGS, NULL},
    {"selective_scan_fwd", py_selective_scan_fwd, METH_VARARGS, NULL},
    {"selective_scan_bwd", py_selective_scan_bwd, METH_VARARGS, NULL},
    {NULL, NULL, 0, NULL},
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT,
    "_cplx_dlpack",
    "Zero-copy DLPack bridge to CUDA complex neural-network ops",
    -1,
    methods,
    NULL,
    NULL,
    NULL,
    NULL,
};

PyMODINIT_FUNC PyInit__cplx_dlpack(void) {
    return PyModule_Create(&moduledef);
}
