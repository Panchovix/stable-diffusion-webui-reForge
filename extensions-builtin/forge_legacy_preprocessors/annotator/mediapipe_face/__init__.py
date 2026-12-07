def apply_mediapipe_face(image, max_faces: int = 1, min_confidence: float = 0.5):
    try:
        import mediapipe as mp
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            f"MediaPipe face annotator requires external binary wheel {exc.name!r} with the legacy solutions API "
            "(mediapipe<0.10.30, last release 0.10.21 on Python <=3.12); "
            "install mediapipe==0.10.21 or launch without --skip-install and --skip-prepare-environment"
        ) from exc
    solutions = getattr(mp, "solutions", None)
    if solutions is None or not hasattr(solutions, "face_mesh"):
        ver = getattr(mp, "__version__", "unknown")
        raise RuntimeError(
            "MediaPipe face annotator requires the legacy mp.solutions.face_mesh API "
            f"(mediapipe<0.10.30, last release 0.10.21 on Python <=3.12), but installed mediapipe {ver} does not expose mp.solutions; "
            "install mediapipe==0.10.21 or launch without --skip-install and --skip-prepare-environment"
        )
    try:
        from .mediapipe_face_common import generate_annotation
    except AttributeError as exc:
        ver = getattr(mp, "__version__", "unknown")
        raise RuntimeError(
            "MediaPipe face annotator requires the legacy mp.solutions API "
            f"(mediapipe<0.10.30, last release 0.10.21 on Python <=3.12), but installed mediapipe {ver} raised AttributeError ({exc}); "
            "install mediapipe==0.10.21 or launch without --skip-install and --skip-prepare-environment"
        ) from exc
    return generate_annotation(image, max_faces, min_confidence)
