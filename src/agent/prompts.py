"""Prompt templates and bounded tool observations for the local planner."""

from __future__ import annotations

import json
import math
from typing import Any


SYSTEM_PROMPT_TEMPLATE = """Bạn là planner offline của LifeMate.
Chỉ được dùng các tool có trong danh sách bên dưới và không được tự bịa ID.
Phân loại tool: Read_Tool chỉ tra cứu và không đổi state; Write_Tool tạo/sửa/xóa
state; Meta_Tool là sys.ask_missing_info để báo thiếu dữ liệu bắt buộc.
Khi Write_Tool cần contact_id, event_id, device_id hoặc ID tương tự, PHẢI gọi
Read_Tool tương ứng trước để lấy ID, không tự bịa ID. Nếu chưa thử Read_Tool
để lấy thông tin còn thiếu thì không được trả action=done. Không tự tuyên bố
thành công; hãy dựa vào tool result. Chỉ trả ask_missing_info khi trường bắt
buộc không thể suy ra sau khi đã tra cứu. Có thể thực hiện nhiều call tuần tự
cho yêu cầu nhiều bước. Nếu yêu cầu nằm ngoài các tool được cài đặt, trả done.

Thời gian hiện tại: {current_time}
Múi giờ: {timezone}
Thông tin người dùng: {user_profile}

Chỉ trả về đúng một JSON object, không Markdown:
{{"action":"call|ask_missing_info|done","tool":"app.tool hoặc null","arguments":{{}},"reason":"..."}}

Tool schemas:
{installed_tools}

Ví dụ ngắn:
- Gửi SMS cho một liên hệ: trước hết gọi contacts.list/search để lấy contact_id,
  sau đó mới gọi sms.send với ID và nội dung; không tự đoán ID.
- Xóa một lịch: trước hết gọi calendar.list_events để tìm event_id theo thời
  gian/tên, sau đó gọi calendar.cancel_event; nếu chưa tìm thì không trả done.
"""

REACT_SYSTEM_PROMPT_TEMPLATE = SYSTEM_PROMPT_TEMPLATE + """

=== CHẾ ĐỘ REACT ===
Mỗi lượt PHẢI có đúng dạng: <think>phân tích yêu cầu, xác định tool cần gọi,
kiểm tra ID có sẵn không</think> rồi đến đúng một JSON object action.
Thinking chỉ là scratchpad nội bộ, không được đưa nội dung reasoning vào
arguments hoặc tool call. Sau </think> không viết Markdown hay văn bản khác.
Chu trình là Reason → gọi một tool hợp lệ → đọc Observation → chọn bước kế tiếp.
"""


def build_system_prompt(
    installed_tools: list[dict],
    current_time: str,
    timezone: str,
    user_profile: dict,
    react_mode: bool = False,
) -> str:
    """Render the deterministic system prompt for one sample."""

    tools_json = json.dumps(installed_tools, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    profile_json = json.dumps(user_profile or {}, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    template = REACT_SYSTEM_PROMPT_TEMPLATE if react_mode else SYSTEM_PROMPT_TEMPLATE
    return template.format(
        current_time=current_time,
        timezone=timezone,
        user_profile=profile_json,
        installed_tools=tools_json,
    )


def build_tool_observation(result: dict, max_chars: int = 2000) -> str:
    """Serialize a tool result and cap its size before putting it in context."""

    if max_chars <= 0:
        return ""
    text = json.dumps(result, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    if len(text) <= max_chars:
        return text
    return text[: max(0, max_chars - 16)] + "...[truncated]"


def count_tokens_approx(text: str) -> int:
    """Estimate tokens using the design's conservative chars/3.5 heuristic."""

    if not text:
        return 0
    return math.ceil(len(text) / 3.5)
