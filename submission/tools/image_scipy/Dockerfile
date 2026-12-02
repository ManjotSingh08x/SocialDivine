# team4389:mid2 + scipy 1.13.1 only, for FINE_SCHEDULE "t8" / "t9" / "t10"
# (sd/render_compare_pnp.py: scipy.optimize.least_squares Huber MAP-PnP). The default schedule never imports scipy.
# --no-deps: numpy 1.26.4 already satisfies scipy, so nothing else in the image changes
# (checked on the Orin: `pip freeze` of the two images differs only by scipy==1.13.1).
#   docker build -t team4389:mid2-scipy submission/tools/image_scipy
# A full rebuild from submission/Dockerfile also installs scipy (requirements.txt pins scipy==1.13.1).
FROM team4389:mid2
RUN pip3 install --no-cache-dir --no-deps scipy==1.13.1
