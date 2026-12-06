Put input clips here (gitignored). Smoke-test clip: OpenCV's `vtest.avi`
(pedestrians, 768x576, 10 fps, 795 frames):

    curl -L -o data/vtest.avi https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/vtest.avi

Own footage should be 30 fps, since the method's whole premise is small motion between frames.
