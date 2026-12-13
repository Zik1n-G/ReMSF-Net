/* Exact binary32 recurrences from apg.py. Compile with strict FP, no FMA. */
#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API
#endif

API void bands(int n, const float *x, const float *b, const float *c,
               float *s, float *t, float *a, float *d) {
    float u[4] = {0}, v[4] = {0};
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < 8; ++j) {
            float y = b[j] * x[i] + s[j];
            s[j] = (b[8+j] * x[i] - b[24+j] * y) + t[j];
            t[j] = b[16+j] * x[i] - b[32+j] * y;
            a[i*8+j] = y;
        }
        for (int j = 0; j < 4; ++j) {
            float in = a[i*8+4+j];
            float y = c[j] * in + u[j];
            u[j] = (c[4+j] * in - c[12+j] * y) + v[j];
            v[j] = c[8+j] * in - c[16+j] * y;
            d[i*4+j] = y;
        }
    }
}

API double power(int n, const float *x, const float *h, const float *l,
                 float s, float t, float *p) {
    float u = 0, v = 0, prev = 0;
    double total = 0;
    for (int i = 0; i < n; ++i) {
        float yh = h[0] * x[i] + s;
        s = (h[1] * x[i] - h[3] * yh) + t;
        t = h[2] * x[i] - h[4] * yh;
        float yl = l[0] * yh + u;
        u = (l[1] * yh - l[3] * yl) + v;
        v = l[2] * yh - l[4] * yl;
        float diff = yl - prev;
        prev = yl;
        total += (double)diff * (double)diff;
        p[i] = diff * diff;
    }
    return total;
}

API void masks(int n, const float *x, float threshold, int mode, unsigned char *out) {
    float fast[54] = {0}, slow[216] = {0}, fs = 0, ss = 0;
    int width = mode == 0 ? 54 : 36;
    for (int i = 0; i < n; ++i) {
        int j = i % width;
        fs = fs + (x[i] - fast[j]);
        fast[j] = x[i];
        if (mode == 0) {
            out[i] = (fs / 54.0f) > threshold;
        } else {
            int k = i % 216;
            ss = ss + (x[i] - slow[k]);
            slow[k] = x[i];
            out[i] = (fs / 36.0f) > ((1.4f * ss) / 216.0f + 0.05f);
        }
    }
}
