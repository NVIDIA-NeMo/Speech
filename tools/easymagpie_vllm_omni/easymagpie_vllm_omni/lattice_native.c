#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdint.h>
#include <string.h>

#define CAT0(a,b) a##b
#define CAT(a,b) CAT0(a,b)
#define STR0(x) #x
#define STR(x) STR0(x)

static int buffer(PyObject *obj, Py_buffer *view, int bytes, int writable) {
    int flags=PyBUF_FORMAT | PyBUF_C_CONTIGUOUS | (writable ? PyBUF_WRITABLE : 0);
    if(PyObject_GetBuffer(obj,view,flags)<0) return 0;
    if(view->itemsize!=bytes) {
        PyBuffer_Release(view);view->obj=NULL;
        PyErr_SetString(PyExc_ValueError,"Native lattice array has an invalid element size");
        return 0;
    }
    return 1;
}

/* Same float64 additions and first-index argmax as the dense NumPy reference.
 * No fast math, reassociation, approximate scores, or terminal-word constraint.
 */
static PyObject *advance(PyObject *self,PyObject *args) {
    PyObject *prev_obj,*emission_obj,*transition_obj,*next_obj,*back_obj;
    Py_buffer prev={0},emission={0},transition={0},next={0},back={0};
    double penalty;
    if(!PyArg_ParseTuple(args,"OOOdOO",&prev_obj,&emission_obj,&transition_obj,&penalty,&next_obj,&back_obj)) return NULL;
    if(!buffer(emission_obj,&emission,8,0) || !buffer(next_obj,&next,8,1) || !buffer(back_obj,&back,4,1)) goto fail;
    Py_ssize_t n=emission.len/8;
    if(next.len!=n*8 || back.len!=n*4) {
        PyErr_SetString(PyExc_ValueError,"Native lattice output shape mismatch");goto fail;
    }
    const double *e=(const double*)emission.buf;
    double *out=(double*)next.buf;
    int32_t *bp=(int32_t*)back.buf;
    if(prev_obj==Py_None) {
        for(Py_ssize_t j=0;j<n;j++){out[j]=e[j]-penalty*(double)(j/2);bp[j]=0;}
    } else {
        if(!buffer(prev_obj,&prev,8,0) || !buffer(transition_obj,&transition,8,0)) goto fail;
        if(prev.len!=n*8 || transition.len!=n*n*8) {
            PyErr_SetString(PyExc_ValueError,"Native lattice transition shape mismatch");goto fail;
        }
        const double *p=(const double*)prev.buf,*tr=(const double*)transition.buf;
        for(Py_ssize_t j=0;j<n;j++){out[j]=p[0]+tr[j];bp[j]=0;}
        for(Py_ssize_t i=1;i<n;i++) {
            const double *row=tr+i*n;
            for(Py_ssize_t j=0;j<n;j++) {
                double value=p[i]+row[j];
                if(value>out[j]){out[j]=value;bp[j]=(int32_t)i;}
            }
        }
        for(Py_ssize_t j=0;j<n;j++)out[j]+=e[j];
    }
    if(prev.obj)PyBuffer_Release(&prev);
    if(transition.obj)PyBuffer_Release(&transition);
    PyBuffer_Release(&emission);PyBuffer_Release(&next);PyBuffer_Release(&back);
    Py_RETURN_NONE;
fail:
    if(prev.obj)PyBuffer_Release(&prev);
    if(transition.obj)PyBuffer_Release(&transition);
    if(emission.obj)PyBuffer_Release(&emission);
    if(next.obj)PyBuffer_Release(&next);
    if(back.obj)PyBuffer_Release(&back);
    return NULL;
}

static PyObject *snapshot(PyObject *self,PyObject *args) {
    PyObject *dp_obj,*addresses_obj,*path_obj,*first_obj,*stop_obj;
    Py_buffer dp={0},addresses={0},path={0},first={0},stop={0};
    if(!PyArg_ParseTuple(args,"OOOOO",&dp_obj,&addresses_obj,&path_obj,&first_obj,&stop_obj))return NULL;
    if(!buffer(dp_obj,&dp,8,0) || !buffer(addresses_obj,&addresses,(int)sizeof(uintptr_t),0) ||
       !buffer(path_obj,&path,4,1) || !buffer(first_obj,&first,4,1) || !buffer(stop_obj,&stop,4,1))goto fail;
    Py_ssize_t frames=path.len/4,states=dp.len/8,words=first.len/4;
    if(addresses.len!=frames*(Py_ssize_t)sizeof(uintptr_t) || stop.len!=first.len || states!=2*words+1) {
        PyErr_SetString(PyExc_ValueError,"Native lattice traceback shape mismatch");goto fail;
    }
    const double *scores=(const double*)dp.buf;
    const uintptr_t *rows=(const uintptr_t*)addresses.buf;
    int32_t *result=(int32_t*)path.buf,*beginnings=(int32_t*)first.buf,*ends=(int32_t*)stop.buf;
    for(Py_ssize_t i=0;i<words;i++){beginnings[i]=-1;ends[i]=-1;}
    if(frames) {
        int32_t state=0;double best=scores[0];
        for(Py_ssize_t i=1;i<states;i++)if(scores[i]>best){best=scores[i];state=(int32_t)i;}
        result[frames-1]=state;
        for(Py_ssize_t t=frames-1;t>0;t--)result[t-1]=((const int32_t*)rows[t])[result[t]];
        for(Py_ssize_t t=0;t<frames;t++) {
            int32_t s=result[t];
            if(s&1){Py_ssize_t word=s/2;if(beginnings[word]<0)beginnings[word]=(int32_t)t;ends[word]=(int32_t)(t+1);}
        }
    }
    PyBuffer_Release(&dp);PyBuffer_Release(&addresses);PyBuffer_Release(&path);PyBuffer_Release(&first);PyBuffer_Release(&stop);
    Py_RETURN_NONE;
fail:
    if(dp.obj)PyBuffer_Release(&dp);
    if(addresses.obj)PyBuffer_Release(&addresses);
    if(path.obj)PyBuffer_Release(&path);
    if(first.obj)PyBuffer_Release(&first);
    if(stop.obj)PyBuffer_Release(&stop);
    return NULL;
}

static PyMethodDef methods[]={{"advance",advance,METH_VARARGS,NULL},{"snapshot",snapshot,METH_VARARGS,NULL},{NULL,NULL,0,NULL}};
static struct PyModuleDef module={PyModuleDef_HEAD_INIT,STR(MODULE_NAME),NULL,-1,methods};
PyMODINIT_FUNC CAT(PyInit_,MODULE_NAME)(void){return PyModule_Create(&module);}
