"""Muse Glimmer patch-grid images sit between two text delimiters."""

from bigrabbit.mm.processor import PromptReplacement

from .patch_grid import PatchGridProcessor

IMAGE_START_ID, IMAGE_END_ID = 200080, 200081  # <|image_start|>, <|image_end|>


class MuseGlimmerMMProcessor(PatchGridProcessor):
    merge_field = "merge_size"

    def process(self, images):
        from transformers.models.muse_glimmer.image_processing_muse_glimmer import smart_resize

        processor = self._image_processor()
        # The checkpoint resizes with Lanczos. Torchvision before 0.27 would substitute bicubic.
        processor.do_resize = False
        resized = []
        for image in images:
            height, width = smart_resize(image.height, image.width, self.cell, self.max_image_tokens)
            resized.append(image.resize((width, height), processor.resample))
        return super().process(resized)

    def prompt_replacement(self, item, start):
        rows = super().prompt_replacement(item, start).full
        return PromptReplacement([IMAGE_START_ID, *rows, IMAGE_END_ID], embed_span=(1, 1 + len(rows)))
