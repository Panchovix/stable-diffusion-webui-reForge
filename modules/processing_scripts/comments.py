from modules import scripts, shared, script_callbacks
import re


def strip_comments(text):
    if not getattr(shared.opts, "enable_prompt_comments", True):
        return text
    text = re.sub(r'(^/\*.*?\*/(\n|$))', '\n', text, flags=re.MULTILINE|re.DOTALL)  # multiline comments (/* */)
    text = re.sub(r'(#.*(\n|$))', '\n', text)  # single line comment (#)
    text = re.sub(r'(//.*(\n|$))', '\n', text)  # single line comment (//)
    text = re.sub(r'(/\*.*(\n|$))|(\*/.*(\n|$))', '\n', text) # dangling multiline comment brackets (/* */)
    #text = re.sub(r'[\n]{3,}', '\n\n', text)  # remove multiple consecutive newlines
    #text = re.sub(r'[ ]{2,}', ' ', text)  # remove multiple consecutive spaces
    #text = text.rstrip() # finally, strip leading and trailing whitespace

    return text


class ScriptStripComments(scripts.Script):
    # it strips the comments of the prompts, whatever the family
    media_tabs = scripts.MEDIA_TABS

    def title(self):
        return "Comments"

    def show(self, is_img2img):
        return scripts.AlwaysVisible

    def process(self, p, *args):
        p.unstripped_all_prompts = list(p.all_prompts)
        p.unstripped_all_negative_prompts = list(p.all_negative_prompts)

        p.all_prompts = [strip_comments(x) for x in p.all_prompts]
        p.all_negative_prompts = [strip_comments(x) for x in p.all_negative_prompts]

        p.stripped_all_prompts_snapshot = list(p.all_prompts)
        p.stripped_all_negative_prompts_snapshot = list(p.all_negative_prompts)

        p.unstripped_main_prompt = p.main_prompt
        p.unstripped_main_negative_prompt = p.main_negative_prompt
        p.main_prompt = strip_comments(p.main_prompt)
        p.main_negative_prompt = strip_comments(p.main_negative_prompt)
        p.stripped_main_prompt_snapshot = p.main_prompt
        p.stripped_main_negative_prompt_snapshot = p.main_negative_prompt

        if getattr(p, 'enable_hr', False):
            p.unstripped_all_hr_prompts = list(p.all_hr_prompts)
            p.unstripped_all_hr_negative_prompts = list(p.all_hr_negative_prompts)

            p.all_hr_prompts = [strip_comments(x) for x in p.all_hr_prompts]
            p.all_hr_negative_prompts = [strip_comments(x) for x in p.all_hr_negative_prompts]

            p.stripped_all_hr_prompts_snapshot = list(p.all_hr_prompts)
            p.stripped_all_hr_negative_prompts_snapshot = list(p.all_hr_negative_prompts)

            if hasattr(p, 'hr_main_prompt'):
                p.unstripped_hr_main_prompt = p.hr_main_prompt
                p.unstripped_hr_main_negative_prompt = p.hr_main_negative_prompt
                p.hr_main_prompt = strip_comments(p.hr_main_prompt)
                p.hr_main_negative_prompt = strip_comments(p.hr_main_negative_prompt)
                p.stripped_hr_main_prompt_snapshot = p.hr_main_prompt
                p.stripped_hr_main_negative_prompt_snapshot = p.hr_main_negative_prompt

            p.hr_prompt = [strip_comments(x) for x in p.hr_prompt] if isinstance(p.hr_prompt, list) else strip_comments(p.hr_prompt)
            p.hr_negative_prompt = [strip_comments(x) for x in p.hr_negative_prompt] if isinstance(p.hr_negative_prompt, list) else strip_comments(p.hr_negative_prompt)


def before_token_counter(params: script_callbacks.BeforeTokenCounterParams):
    params.prompt = strip_comments(params.prompt)


script_callbacks.on_before_token_counter(before_token_counter)


shared.options_templates.update(shared.options_section(('sd', "Diffusion models", "sd"), {
    "enable_prompt_comments": shared.OptionInfo(True, "Interpret prompt comments").info("Treat #, // and /* */ as comments. Turn off for literal text such as hex colors, URLs and JSON, including negative and Hires prompts."),
    "enable_prompt_comments_def": shared.OptionInfo(False, "Save comments").info("Keep the original comments in generation metadata when comment processing is enabled. This does not send comments to the model."),
}))
