// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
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

/* Existing float64 lattice recurrence and traceback are unchanged. */
enum { F_START, F_END, F_STATUS, F_FORCED, F_CONFIDENCE, F_EMITTED, F_INPUT, F_COUNT };
static PyObject *pub_keys[F_COUNT];
static PyObject *pub_active, *pub_final, *pub_provisional, *pub_unaligned, *pub_aligned;

static PyObject *pub_get(PyObject *dict, int field) {
    PyObject *value = PyDict_GetItemWithError(dict, pub_keys[field]);
    if (!value && !PyErr_Occurred()) PyErr_SetObject(PyExc_KeyError, pub_keys[field]);
    return value;
}

static int pub_equal(PyObject *left, PyObject *right) {
    if (!PyDict_Check(left) || !PyDict_Check(right)) return 0;
    int a = PyDict_Contains(left, pub_keys[F_EMITTED]);
    int b = PyDict_Contains(right, pub_keys[F_EMITTED]);
    if (a < 0 || b < 0) return -1;
    if (PyDict_Size(left) - a != PyDict_Size(right) - b) return 0;
    Py_ssize_t position = 0;
    PyObject *key, *value;
    while (PyDict_Next(left, &position, &key, &value)) {
        int emitted = PyObject_RichCompareBool(key, pub_keys[F_EMITTED], Py_EQ);
        if (emitted < 0) return -1;
        if (emitted) continue;
        PyObject *other = PyDict_GetItemWithError(right, key);
        if (!other) return PyErr_Occurred() ? -1 : 0;
        int equal = PyObject_RichCompareBool(value, other, Py_EQ);
        if (equal <= 0) return equal;
    }
    return 1;
}

static PyObject *publish_tokens(PyObject *self, PyObject *args) {
    PyObject *adapter, *decoder, *spans, *owners, *now;
    PyObject *registrations=NULL, *records=NULL, *previous=NULL, *signatures=NULL;
    PyObject *force=NULL, *lattice=NULL, *closed=NULL, *method=NULL, *tokens=NULL, *changed=NULL;
    PyObject *owner_list=NULL, *key=NULL, *signature=NULL, *record=NULL, *value=NULL;
    if (!PyArg_ParseTuple(args, "OOOOO", &adapter, &decoder, &spans, &owners, &now)) return NULL;
    registrations=PyObject_GetAttrString(decoder,"registrations");
    records=PyObject_GetAttrString(decoder,"token_records");
    previous=PyObject_GetAttrString(adapter,"previous_tokens");
    signatures=PyObject_GetAttrString(adapter,"record_signatures");
    force=PyObject_GetAttrString(adapter,"force_token_refresh");
    lattice=PyObject_GetAttrString(adapter,"lattice");
    method=PyObject_GetAttrString(decoder,"_token_record");
    if (!registrations || !records || !previous || !signatures || !force || !lattice || !method) goto fail;
    closed=PyObject_GetAttrString(lattice,"closed");
    if (!closed) goto fail;
    if (!PyDict_Check(registrations) || !PyDict_Check(records) || !PyDict_Check(previous) ||
        !PyDict_Check(signatures) || !PyDict_Check(owners) || !PyList_Check(spans)) {
        PyErr_SetString(PyExc_TypeError,"Native publication requires decoder dictionaries and span list"); goto fail;
    }
    int forced=PyObject_IsTrue(force), ended=PyObject_IsTrue(closed);
    if (forced < 0 || ended < 0) goto fail;
    tokens=PyDict_Copy(previous); changed=PyDict_New();
    if (!tokens || !changed) goto fail;
    Py_ssize_t position=0;
    PyObject *index, *registration;
    while (PyDict_Next(registrations,&position,&index,&registration)) {
        PyObject *input=pub_get(registration,F_INPUT);
        if (!input) goto fail;
        key=PyObject_Str(input);
        PyObject *owned=PyDict_GetItemWithError(owners,input);
        if (!owned) { if (!PyErr_Occurred()) PyErr_SetObject(PyExc_KeyError,input); goto fail; }
        owner_list=PySequence_Fast(owned,"Token owners must be a sequence");
        if (!key || !owner_list) goto fail;
        PyObject *start=Py_None, *end=Py_None;
        int active=0, found=0;
        for (Py_ssize_t i=0;i<PySequence_Fast_GET_SIZE(owner_list);i++) {
            Py_ssize_t word=PyLong_AsSsize_t(PySequence_Fast_GET_ITEM(owner_list,i));
            if (word == -1 && PyErr_Occurred()) goto fail;
            if (word < 0 || word >= PyList_GET_SIZE(spans)) { PyErr_SetString(PyExc_IndexError,"Word owner outside span list"); goto fail; }
            PyObject *span=PyList_GET_ITEM(spans,word), *begin=pub_get(span,F_START);
            if (!begin) goto fail;
            if (begin == Py_None) continue;
            found=1;
            int less=start==Py_None ? 1 : PyObject_RichCompareBool(begin,start,Py_LT);
            if (less < 0) goto fail;
            if (less) start=begin;
            PyObject *status=pub_get(span,F_STATUS);
            if (!status) goto fail;
            int is_active=PyObject_RichCompareBool(status,pub_active,Py_EQ);
            if (is_active < 0) goto fail;
            active |= is_active;
        }
        if (found && !active) {
            for (Py_ssize_t i=0;i<PySequence_Fast_GET_SIZE(owner_list);i++) {
                Py_ssize_t word=PyLong_AsSsize_t(PySequence_Fast_GET_ITEM(owner_list,i));
                PyObject *span=PyList_GET_ITEM(spans,word), *begin=pub_get(span,F_START);
                if (begin == Py_None) continue;
                PyObject *stop=pub_get(span,F_END);
                if (!stop) goto fail;
                int greater=end==Py_None ? 1 : PyObject_RichCompareBool(stop,end,Py_GT);
                if (greater < 0) goto fail;
                if (greater) end=stop;
            }
        }
        PyObject *status=!found ? pub_unaligned : active ? pub_active : ended ? pub_final : pub_provisional;
        signature=PyTuple_Pack(3,start,end,status);
        if (!signature) goto fail;
        PyObject *old_signature=PyDict_GetItemWithError(signatures,index);
        if (!old_signature && PyErr_Occurred()) goto fail;
        int same=old_signature ? PyObject_RichCompareBool(old_signature,signature,Py_EQ) : 0;
        if (same < 0) goto fail;
        if (!forced && same) { Py_CLEAR(key); Py_CLEAR(owner_list); Py_CLEAR(signature); continue; }
        record=Py_BuildValue("{O:O,O:O,O:O,O:O,O:O,O:O}",pub_keys[F_START],start,pub_keys[F_END],end,
            pub_keys[F_STATUS],status,pub_keys[F_FORCED],Py_False,pub_keys[F_CONFIDENCE],Py_None,pub_keys[F_EMITTED],now);
        if (!record || PyDict_SetItem(records,index,record)<0) goto fail;
        value=PyObject_CallOneArg(method,index);
        if (!value) goto fail;
        PyObject *old=PyDict_GetItemWithError(previous,key);
        if (!old && PyErr_Occurred()) goto fail;
        int equal=(old && old!=Py_None) ? pub_equal(old,value) : 0;
        if (equal < 0) goto fail;
        if (equal) {
            PyObject *emitted=pub_get(old,F_EMITTED);
            if (!emitted || PyDict_SetItem(value,pub_keys[F_EMITTED],emitted)<0 || PyDict_SetItem(record,pub_keys[F_EMITTED],emitted)<0) goto fail;
        } else if (PyDict_SetItem(changed,key,value)<0) goto fail;
        if (PyDict_SetItem(tokens,key,value)<0 || PyDict_SetItem(signatures,index,signature)<0) goto fail;
        Py_CLEAR(key); Py_CLEAR(owner_list); Py_CLEAR(signature); Py_CLEAR(record); Py_CLEAR(value);
    }
    if (PyObject_SetAttrString(adapter,"previous_tokens",tokens)<0 || PyObject_SetAttrString(adapter,"force_token_refresh",Py_False)<0) goto fail;
    Py_DECREF(registrations);Py_DECREF(records);Py_DECREF(previous);Py_DECREF(signatures);Py_DECREF(force);
    Py_DECREF(lattice);Py_DECREF(closed);Py_DECREF(method);Py_DECREF(tokens);
    return changed;
fail:
    Py_XDECREF(registrations);Py_XDECREF(records);Py_XDECREF(previous);Py_XDECREF(signatures);Py_XDECREF(force);
    Py_XDECREF(lattice);Py_XDECREF(closed);Py_XDECREF(method);Py_XDECREF(tokens);Py_XDECREF(changed);
    Py_XDECREF(owner_list);Py_XDECREF(key);Py_XDECREF(signature);Py_XDECREF(record);Py_XDECREF(value);
    return NULL;
}

static PyObject *pool_words(PyObject *self, PyObject *args) {
    PyObject *probabilities,*indices,*registrations,*owners,*unknown,*mass;
    Py_ssize_t offsets; double total; Py_buffer p={0},m={0};
    if (!PyArg_ParseTuple(args,"OdOOOOOn",&probabilities,&total,&indices,&registrations,&owners,&unknown,&mass,&offsets)) return NULL;
    if (!buffer(probabilities,&p,8,0) || !buffer(mass,&m,8,1)) goto fail;
    PyObject *sequence=PySequence_Fast(indices,"Token indices must be a sequence");
    if (!sequence) goto fail;
    if (PySequence_Fast_GET_SIZE(sequence)!=p.len/8 || !PyDict_Check(registrations) || !PyDict_Check(owners)) {
        Py_DECREF(sequence);PyErr_SetString(PyExc_ValueError,"Native word pooling shape mismatch");goto fail;
    }
    for (Py_ssize_t i=0;i<p.len/8;i++) {
        PyObject *index=PySequence_Fast_GET_ITEM(sequence,i),*registration=PyDict_GetItemWithError(registrations,index);
        if (!registration) { if(!PyErr_Occurred())PyErr_SetObject(PyExc_KeyError,index);Py_DECREF(sequence);goto fail; }
        PyObject *input=pub_get(registration,F_INPUT);
        if (!input) {Py_DECREF(sequence);goto fail;}
        Py_ssize_t token=PyLong_AsSsize_t(input);int missing=PySet_Contains(unknown,input);
        if (PyErr_Occurred() || missing<0) {Py_DECREF(sequence);goto fail;}
        if (token>=offsets || missing) {Py_DECREF(sequence);PyErr_SetString(PyExc_ValueError,"Original-score lattice requires lossless offsets for every consumed text token");goto fail;}
        PyObject *owned=PyDict_GetItemWithError(owners,input);
        if (!owned) {if(!PyErr_Occurred())PyErr_SetObject(PyExc_KeyError,input);Py_DECREF(sequence);goto fail;}
        PyObject *targets=PySequence_Fast(owned,"Word owners must be a sequence");
        if (!targets) {Py_DECREF(sequence);goto fail;}
        Py_ssize_t count=PySequence_Fast_GET_SIZE(targets);
        double normalized=((const double*)p.buf)[i]/total;
        for (Py_ssize_t j=0;j<count;j++) {
            Py_ssize_t owner=PyLong_AsSsize_t(PySequence_Fast_GET_ITEM(targets,j));
            if (PyErr_Occurred() || owner<0 || owner>=m.len/8) {
                if(!PyErr_Occurred())PyErr_SetString(PyExc_IndexError,"Word owner outside mass array");
                Py_DECREF(targets);Py_DECREF(sequence);goto fail;
            }
            ((double*)m.buf)[owner] += normalized/(double)count;
        }
        Py_DECREF(targets);
    }
    Py_DECREF(sequence);PyBuffer_Release(&p);PyBuffer_Release(&m);Py_RETURN_NONE;
fail:
    if(p.obj)PyBuffer_Release(&p);if(m.obj)PyBuffer_Release(&m);return NULL;
}

static int init_publication_keys(void) {
    const char *names[]={"start","end","status","forced","confidence","emitted_at","input_token_index"};
    for(int i=0;i<F_COUNT;i++){pub_keys[i]=PyUnicode_InternFromString(names[i]);if(!pub_keys[i])return -1;}
    pub_active=PyUnicode_InternFromString("active");pub_final=PyUnicode_InternFromString("final");
    pub_provisional=PyUnicode_InternFromString("provisional");pub_unaligned=PyUnicode_InternFromString("unaligned");
    pub_aligned=PyUnicode_InternFromString("aligned");
    return pub_active && pub_final && pub_provisional && pub_unaligned && pub_aligned ? 0 : -1;
}

/* Build the existing public records without Python loops. DP is unchanged. */
static PyObject *record_key_observed, *record_keys[7];

static PyObject *word_spans(PyObject *self, PyObject *args) {
    PyObject *first_obj, *stop_obj, *starts, *ends, *result=NULL, *record=NULL;
    Py_buffer first={0},stop={0}; int closed;
    if (!PyArg_ParseTuple(args,"OOOOp",&first_obj,&stop_obj,&starts,&ends,&closed)) return NULL;
    if (!buffer(first_obj,&first,4,0) || !buffer(stop_obj,&stop,4,0)) goto fail;
    if (first.len!=stop.len || !PyList_Check(starts) || !PyList_Check(ends) || PyList_GET_SIZE(starts)!=PyList_GET_SIZE(ends)) {
        PyErr_SetString(PyExc_ValueError,"Invalid native span arrays");goto fail;
    }
    Py_ssize_t count=first.len/4,frames=PyList_GET_SIZE(starts);
    const int32_t *beginnings=(const int32_t*)first.buf,*stops=(const int32_t*)stop.buf;
    result=PyList_New(count);if(!result)goto fail;
    for(Py_ssize_t i=0;i<count;i++) {
        int32_t begin=beginnings[i],end=stops[i];
        PyObject *start=Py_None,*finish=Py_None,*observed=Py_None,*status=pub_unaligned;
        if(begin>=0) {
            if(end<=begin || end>frames) {PyErr_SetString(PyExc_ValueError,"Native span outside generated frames");goto fail;}
            int active=end==frames && !closed;
            start=PyList_GET_ITEM(starts,begin);observed=PyList_GET_ITEM(ends,end-1);
            finish=active?Py_None:observed;status=active?pub_active:(closed?pub_final:pub_provisional);
        }
        record=PyDict_New();if(!record)goto fail;
        if(PyDict_SetItem(record,pub_keys[F_START],start)<0 || PyDict_SetItem(record,pub_keys[F_END],finish)<0 ||
           PyDict_SetItem(record,record_key_observed,observed)<0 || PyDict_SetItem(record,pub_keys[F_STATUS],status)<0)goto fail;
        PyList_SET_ITEM(result,i,record);record=NULL;
    }
    PyBuffer_Release(&first);PyBuffer_Release(&stop);return result;
fail:
    Py_XDECREF(record);Py_XDECREF(result);
    if(first.obj)PyBuffer_Release(&first);if(stop.obj)PyBuffer_Release(&stop);return NULL;
}

static PyObject *character_records(PyObject *self, PyObject *args) {
    PyObject *decoder,*indices,*text=NULL,*covered_all=NULL,*input_ids=NULL,*mapping=NULL,*records=NULL;
    PyObject *sequence=NULL,*result=NULL,*record=NULL,*token_ids=NULL,*character=NULL,*key=NULL;
    if(!PyArg_ParseTuple(args,"OO",&decoder,&indices))return NULL;
    text=PyObject_GetAttrString(decoder,"text");covered_all=PyObject_GetAttrString(decoder,"_character_tokens");
    input_ids=PyObject_GetAttrString(decoder,"input_ids");mapping=PyObject_GetAttrString(decoder,"_input_to_alignment");
    records=PyObject_GetAttrString(decoder,"token_records");
    if(!text || !covered_all || !input_ids || !mapping || !records)goto fail;
    if(!PyUnicode_Check(text) || !PyList_Check(covered_all) || !PyList_Check(input_ids) || !PyDict_Check(mapping) || !PyDict_Check(records)) {
        PyErr_SetString(PyExc_ValueError,"Invalid native character mappings");goto fail;
    }
    sequence=PySequence_Fast(indices,"Character indices must be a sequence");if(!sequence)goto fail;
    result=PyDict_New();if(!result)goto fail;
    for(Py_ssize_t j=0;j<PySequence_Fast_GET_SIZE(sequence);j++) {
        PyObject *index=PySequence_Fast_GET_ITEM(sequence,j);
        Py_ssize_t position=PyLong_AsSsize_t(index);
        if(PyErr_Occurred())goto fail;
        if(position<0 || position>=PyUnicode_GET_LENGTH(text) || position>=PyList_GET_SIZE(covered_all)) {
            PyErr_SetString(PyExc_IndexError,"Character outside text mapping");goto fail;
        }
        PyObject *covered=PyList_GET_ITEM(covered_all,position);
        if(!PyList_Check(covered)){PyErr_SetString(PyExc_ValueError,"Invalid character token list");goto fail;}
        Py_ssize_t n=PyList_GET_SIZE(covered);int forced=0;
        PyObject *start=Py_None,*end=Py_None;
        token_ids=PyList_New(n);if(!token_ids)goto fail;
        for(Py_ssize_t i=0;i<n;i++) {
            PyObject *token=PyList_GET_ITEM(covered,i);Py_ssize_t t=PyLong_AsSsize_t(token);
            if(PyErr_Occurred())goto fail;
            if(t<0 || t>=PyList_GET_SIZE(input_ids)){PyErr_SetString(PyExc_IndexError,"Token outside input IDs");goto fail;}
            PyList_SET_ITEM(token_ids,i,Py_NewRef(PyList_GET_ITEM(input_ids,t)));
            PyObject *alignment=PyDict_GetItemWithError(mapping,token);
            if(!alignment){if(PyErr_Occurred())goto fail;continue;}
            PyObject *r=PyDict_GetItemWithError(records,alignment);
            if(!r){if(PyErr_Occurred())goto fail;continue;}
            if(!PyDict_Check(r)){PyErr_SetString(PyExc_ValueError,"Invalid token record");goto fail;}
            PyObject *value=PyDict_GetItemWithError(r,pub_keys[F_START]);
            if(!value && PyErr_Occurred())goto fail;
            if(value && value!=Py_None) {
                int less=start==Py_None?1:PyObject_RichCompareBool(value,start,Py_LT);if(less<0)goto fail;
                if(less)start=value;
            }
            value=PyDict_GetItemWithError(r,pub_keys[F_END]);
            if(!value && PyErr_Occurred())goto fail;
            if(value && value!=Py_None) {
                int greater=end==Py_None?1:PyObject_RichCompareBool(value,end,Py_GT);if(greater<0)goto fail;
                if(greater)end=value;
            }
            value=PyDict_GetItemWithError(r,pub_keys[F_FORCED]);
            if(!value && PyErr_Occurred())goto fail;
            if(value && !forced){forced=PyObject_IsTrue(value);if(forced<0)goto fail;}
        }
        character=PyUnicode_Substring(text,position,position+1);key=PyObject_Str(index);record=PyDict_New();
        if(!character || !key || !record)goto fail;
        if(PyDict_SetItem(record,record_keys[0],index)<0 || PyDict_SetItem(record,record_keys[1],character)<0 ||
           PyDict_SetItem(record,record_keys[2],covered)<0 || PyDict_SetItem(record,record_keys[3],token_ids)<0 ||
           PyDict_SetItem(record,record_keys[4],start)<0 || PyDict_SetItem(record,pub_keys[F_START],start)<0 ||
           PyDict_SetItem(record,pub_keys[F_END],end)<0 || PyDict_SetItem(record,pub_keys[F_FORCED],forced?Py_True:Py_False)<0 ||
           PyDict_SetItem(record,pub_keys[F_STATUS],start==Py_None?pub_unaligned:pub_aligned)<0 || PyDict_SetItem(result,key,record)<0)goto fail;
        Py_CLEAR(record);Py_CLEAR(key);Py_CLEAR(character);Py_CLEAR(token_ids);
    }
    Py_DECREF(text);Py_DECREF(covered_all);Py_DECREF(input_ids);Py_DECREF(mapping);Py_DECREF(records);Py_DECREF(sequence);return result;
fail:
    Py_XDECREF(text);Py_XDECREF(covered_all);Py_XDECREF(input_ids);Py_XDECREF(mapping);Py_XDECREF(records);Py_XDECREF(sequence);
    Py_XDECREF(result);Py_XDECREF(record);Py_XDECREF(token_ids);Py_XDECREF(character);Py_XDECREF(key);return NULL;
}

static int init_record_builder_keys(void) {
    const char *names[]={"character_index","character","token_indices","token_ids","time_seconds"};
    record_key_observed=PyUnicode_InternFromString("observed_until");if(!record_key_observed)return -1;
    for(int i=0;i<5;i++){record_keys[i]=PyUnicode_InternFromString(names[i]);if(!record_keys[i])return -1;}
    return 0;
}

static PyMethodDef methods[]={{"advance",advance,METH_VARARGS,NULL},{"snapshot",snapshot,METH_VARARGS,NULL},{"publish_tokens",publish_tokens,METH_VARARGS,NULL},{"pool_words",pool_words,METH_VARARGS,NULL},{"word_spans",word_spans,METH_VARARGS,NULL},{"character_records",character_records,METH_VARARGS,NULL},{NULL,NULL,0,NULL}};
static struct PyModuleDef module={PyModuleDef_HEAD_INIT,STR(MODULE_NAME),NULL,-1,methods};
PyMODINIT_FUNC CAT(PyInit_,MODULE_NAME)(void){if(init_publication_keys()<0 || init_record_builder_keys()<0)return NULL;return PyModule_Create(&module);}
