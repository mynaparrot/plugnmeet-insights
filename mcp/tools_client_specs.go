package mcp

import (
	"context"
	"strings"
	"time"

	"github.com/mynaparrot/plugnmeet-protocol/plugnmeet"

	"github.com/mynaparrot/plugnmeet-insights"
)

// Client-delegated tool names. The whiteboard and the notepad live in the
// browser, so b-server only declares them; a-client executes them.
const (
	ToolNotepadWrite = "notepad_write"
	ToolNotepadRead  = "notepad_read"

	ToolWhiteboardWriteContent    = "whiteboard_write_content"
	ToolWhiteboardDrawShapes      = "whiteboard_draw_shapes"
	ToolWhiteboardDrawGraph       = "whiteboard_draw_graph"
	ToolWhiteboardDrawChart       = "whiteboard_draw_chart"
	ToolWhiteboardDrawFreehandSVG = "whiteboard_draw_freehand_svg"
	ToolWhiteboardDrawDiagram     = "whiteboard_draw_diagram"
	ToolWhiteboardLaserPoint      = "whiteboard_laser_point"
	ToolWhiteboardManageBoard     = "whiteboard_manage_board"
	ToolWhiteboardCaptureSnapshot = "whiteboard_capture_snapshot"

	animatedClientToolTimeout = 15 * time.Second
)

// The wait clock is a server-side control tool: it is declared here because the
// same expected_user_wait_seconds property is offered on the workspace tools.
const (
	ToolManageUserWaitClock = "manage_user_wait_clock"

	MinExpectedUserWaitSeconds = 3
	MaxExpectedUserWaitSeconds = 180
)

// expectedUserWaitProp is the optional per-tool wait time: the agent sets how
// long it gives the participant before it checks in on its own.
func expectedUserWaitProp() map[string]any {
	return intProp("How many seconds to give the participant to read, think, reply, or complete this task in silence "+
		"before you gently check in (3-6s for a greeting or quick reply, 10-18s for reading a diagram/note, "+
		"15-25s for a quiz/poll, 25-60s for drawing/writing on the board/notepad).",
		MinExpectedUserWaitSeconds, MaxExpectedUserWaitSeconds)
}

// BuildRoomToolRegistry registers every tool the room's features allow.
func BuildRoomToolRegistry(features *plugnmeet.InsightsAIAgentFeatures, deps ToolDependencies) *Registry {
	if features == nil {
		features = &plugnmeet.InsightsAIAgentFeatures{}
	}

	reg := NewRegistry()

	if features.AllowPolls {
		registerPollTools(reg, deps)
	}
	if features.AllowChatMessage {
		registerChatTools(reg, deps)
	}
	registerRoomTools(reg, deps)
	registerProgressTools(reg, deps)
	if features.AllowWebFetch {
		registerKnowledgeTools(reg, features, deps)
	}
	if features.AllowNotepadWrite {
		registerNotepadTools(reg, deps)
	}
	if features.AllowWhiteboardWrite {
		registerWhiteboardTools(reg, deps)
	}
	if features.AllowWhiteboardWrite || features.AllowNotepadWrite {
		registerWorkspaceLockTool(reg, deps)
	}
	registerSpeechEvalTools(reg, deps)
	registerExternalMCPTools(reg, deps)
	// Room-administration tools. Their backends are nil outside the real wiring,
	// so every existing registry keeps exactly the tools it had before.
	registerBreakoutTools(reg, deps)
	registerInsightsTools(reg, deps)
	registerRoomOpsTools(reg, deps)
	registerParticipantTools(reg, deps)
	for _, tool := range deps.ExtraTools {
		reg.Register(tool)
	}

	return reg
}

// BuildAdminTextChatToolRegistry is the tool set of an AI text chat session run
// by a room administrator: every room, whiteboard, notepad, poll, chat and
// administration tool plus the external MCP servers scoped to the text chat.
// A text chat session always previews a quiz before it reaches the room, so the
// quiz approval flow replaces the direct create_quiz tool. features only
// supplies the knowledge/web-fetch configuration.
func BuildAdminTextChatToolRegistry(features *plugnmeet.InsightsAIAgentFeatures, deps ToolDependencies) *Registry {
	deps.RequireQuizApproval = true
	deps.MCPScope = MCPScopeTextChat

	room := &plugnmeet.InsightsAIAgentFeatures{
		AllowPolls:           true,
		AllowChatMessage:     true,
		AllowNotepadWrite:    true,
		AllowWhiteboardWrite: true,
		AllowVisionCapture:   true,
	}
	if features != nil {
		room.AllowWebFetch = features.GetAllowWebFetch()
		room.AllowedKnowledgeUrls = features.GetAllowedKnowledgeUrls()
		room.KnowledgeCacheTtlSeconds = features.GetKnowledgeCacheTtlSeconds()
	}

	return BuildRoomToolRegistry(room, deps)
}

func registerNotepadTools(reg *Registry, deps ToolDependencies) {
	reg.Register(&Tool{
		Kind: ToolKindClient,
		Spec: &insights.MCPToolSpec{
			Name:        ToolNotepadRead,
			Description: "Read the shared notepad blocks separated by author (\"agent\" vs \"participant\").",
			InputSchema: objectSchema(map[string]any{}),
		},
	})

	reg.Register(&Tool{
		Kind: ToolKindClient,
		Spec: &insights.MCPToolSpec{
			Name: ToolNotepadWrite,
			Description: "Write or mark compact Markdown in the shared notepad (automatically opens and brings the " +
				"shared notepad into view). Never use # (H1) headings — the panel is compact; use ### or ## for " +
				"section headings and **bold** for sub-labels. To mark mistakes inline, call notepad_read for block " +
				"ids, then use mode=\"replace_block\" with block_id (e.g. \"~~wrong~~ **correct**\").",
			InputSchema: objectSchema(map[string]any{
				"markdown": stringProp("Markdown content. Never use # (H1) headings; use ### or ## for section "+
					"headings and **bold** for sub-labels.", 8000),
				"mode": enumProp("Write mode (optional, defaults to 'append'): 'append', 'insert_section' (under "+
					"heading), 'replace_block' (update block_id in-place), or 'replace' (overwrite all).",
					"replace", "append", "insert_section", "replace_block"),
				"heading":                    stringProp("Section heading for insert_section.", 120),
				"block_id":                   stringProp("Block id from notepad_read for replace_block.", 120),
				"expected_user_wait_seconds": expectedUserWaitProp(),
			}, "markdown"),
		},
		Prepare: func(ctx context.Context, call ToolCall) error {
			if deps.Notepad == nil {
				return nil
			}
			return deps.Notepad.EnsureNotepadActive(ctx, call.RoomID)
		},
	})
}

// whiteboardPrepare brings the whiteboard into view before a whiteboard call is
// delegated, so the participant sees where the agent is drawing.
func whiteboardPrepare(deps ToolDependencies) func(ctx context.Context, call ToolCall) error {
	return func(ctx context.Context, call ToolCall) error {
		if deps.Whiteboard == nil {
			return nil
		}
		return deps.Whiteboard.EnsureWhiteboardVisible(ctx, call.RoomID)
	}
}

// prepareManageBoard reveals the whiteboard first and then applies an explicit
// unlock_board / lock_board / close_board request exactly like set_workspace_lock
// does. close_board is the exception: it must hide the board, never reveal it.
func prepareManageBoard(deps ToolDependencies) func(ctx context.Context, call ToolCall) error {
	reveal := whiteboardPrepare(deps)
	return func(ctx context.Context, call ToolCall) error {
		var in struct {
			Action string `json:"action"`
		}
		action := ""
		if err := decodeArgs(call, &in); err == nil {
			action = strings.TrimSpace(in.Action)
		}

		if action == "close_board" && deps.Room != nil {
			if err := deps.Room.SetWorkspaceLock(ctx, call.RoomID, "whiteboard", true, "all"); err != nil {
				return err
			}
			return deps.Room.SetWorkspaceVisibility(ctx, call.RoomID, "whiteboard", false)
		}

		if err := reveal(ctx, call); err != nil {
			return err
		}
		if deps.Room == nil {
			return nil
		}

		switch action {
		case "unlock_board":
			return deps.Room.SetWorkspaceLock(ctx, call.RoomID, "whiteboard", false, "all")
		case "lock_board":
			return deps.Room.SetWorkspaceLock(ctx, call.RoomID, "whiteboard", true, "all")
		}
		return nil
	}
}

// whiteboardLayoutPropDesc and whiteboardAnchorPropDesc describe the group-based
// placement model every whiteboard drawing tool shares.
const whiteboardLayoutPropDesc = "Placement: \"free_space\" (default) or \"page_center\" always starts a new section " +
	"row below existing content — use it for a new or unrelated topic/step. \"right_of_element\" or " +
	"\"left_of_element\" with anchor_element_id (the target group's anchorElementId, its groupId, or any element id " +
	"in it) places content side-by-side, so use it ONLY for related content (e.g. explanation sticky notes/cards " +
	"beside a diagram, or two side-by-side examples of the same topic). \"below_element\"/\"above_element\" stacks " +
	"directly under/above a specific group, \"inside_element\" draws inside a specific shape."

const whiteboardAnchorPropDesc = "Target element id for anchored layouts: the target group's anchorElementId, its " +
	"groupId, or any element id inside that group. With right_of_element/left_of_element/below_element/" +
	"above_element it may be omitted (or passed as \"last\"/\"latest\") to anchor to the group drawn most recently " +
	"on the page, which is what a follow-up beside your previous drawing needs."

const whiteboardGroupResultDesc = " Each call creates one visual group and returns groupId, anchorElementId, " +
	"elementIds, bbox and pageBounds."

const whiteboardWriteXYPropDesc = "Optional best-effort scene coordinate; omit for automatic placement. " +
	"The client may relocate it for collisions or bounds."

const whiteboardVertexLabelsPropDesc = "Vertex labels for this one shape; \"\" skips a slot. Rectangle takes " +
	"four in [top-left, top-right, bottom-right, bottom-left] order, diamond four in " +
	"[top, right, bottom, left] order, triangle exactly three in [top, bottom-right, bottom-left] " +
	"order (rectangle or diamond ABCD is that shape with [\"A\",\"B\",\"C\",\"D\"], triangle ABC with " +
	"[\"A\",\"B\",\"C\"]). right_triangle and scalene_triangle take exactly three, parallelogram and " +
	"trapezium exactly four, regular_polygon exactly as many as its sides (3-8), and angle exactly three " +
	"in [A, B, C] order where B is the vertex both sides share, A sits on the first side and C on the " +
	"second, always in the shape's own vertex order with regular_polygon starting at the top and going " +
	"clockwise; never name vertices with a comparison_table/write_content, with extra marker shapes, or " +
	"with anchored/relative labels."

const whiteboardShapeSizePropDesc = "Positive size of a closed shape. For line and arrow it is a signed " +
	"delta instead, starting at x/y: width 0 or height 0 draws a true horizontal or vertical stroke, and " +
	"a negative value draws it the other way. Geometry bigger than the printable page is scaled down on " +
	"the client."

func registerWhiteboardTools(reg *Registry, deps ToolDependencies) {
	prepare := whiteboardPrepare(deps)

	reg.Register(&Tool{
		Kind: ToolKindClient,
		Spec: &insights.MCPToolSpec{
			Name: ToolWhiteboardWriteContent,
			Description: "Write text headings/notes, vocabulary cards, sticky notes, or a bordered table " +
				"(style=\"comparison_table\" with blocks=[{columns:[\"Col 1\",\"Col 2\"]}]; use \"\" for blank cells). " +
				"Placed automatically; optional x/y are best-effort scene coordinates that may be relocated " +
				"for collisions or bounds. Write math in Unicode (∫, π, √, ², ≠, ≤, ≥), never LaTeX." + whiteboardGroupResultDesc +
				" Heading and body prose blocks in one call stack vertically as one group. For sticky_note or " +
				"vocabulary_card, cards_per_row sets how many cards share a row (1 = one below another, 2/3/4 = " +
				"short related items, features or vocabulary); choose it from the content, never from the style, " +
				"and pass it on every card-style call. Wide cards may reduce how many fit on a row, and card_rows in the " +
				"result reports the rows actually used. Blocks that belong together (e.g. a title plus numbered " +
				"explanation cards beside a diagram) go in one call, with layout=\"right_of_element\" and " +
				"anchor_element_id set to the diagram's anchorElementId or groupId.",
			InputSchema: objectSchema(map[string]any{
				"layout":            enumProp(whiteboardLayoutPropDesc, "free_space", "inside_element", "below_element", "above_element", "right_of_element", "left_of_element", "page_center"),
				"anchor_element_id": stringProp(whiteboardAnchorPropDesc, 120),
				"x":                 map[string]any{"type": "number", "description": whiteboardWriteXYPropDesc},
				"y":                 map[string]any{"type": "number", "description": whiteboardWriteXYPropDesc},
				"style":             enumProp("Visual style.", "heading", "body", "vocabulary_card", "sticky_note", "comparison_table"),
				"blocks": arrayProp("Content blocks or table rows.", objectSchema(map[string]any{
					"text":     stringProp("Block text (optional when columns is set).", 400),
					"emphasis": enumProp("Text emphasis.", "none", "bold", "highlight", "underline"),
					"columns":  arrayProp("Table row cells (2-5 cells; \"\" for blank).", stringProp("", 200), 0, 5),
				}), 1, 16),
				"cards_per_row": intProp("Cards per row for sticky_note/vocabulary_card, chosen from the content: "+
					"1 = one below another for sequential detail, 2/3/4 for short related items, features or "+
					"vocabulary. Wide cards wrap sooner, and card_rows in the result reports the effective row "+
					"counts. Ignored by other styles. Default 1.", 1, 16),
				"font_size":                  intProp("Font size (px).", 12, 48),
				"color":                      enumProp("Colour (black for teaching; contrasting colour like red for corrections).", "black", "blue", "red", "green", "orange", "violet"),
				"expected_user_wait_seconds": expectedUserWaitProp(),
			}, "blocks"),
		},
		Prepare: prepare,
	})

	reg.Register(&Tool{
		Kind: ToolKindClient,
		Spec: &insights.MCPToolSpec{
			Name: ToolWhiteboardDrawShapes,
			Description: "The ONLY tool for geometric shapes (rectangle, ellipse, circle, diamond, triangle, " +
				"arrow, line, right_triangle, scalene_triangle, parallelogram, trapezium, regular_polygon, " +
				"angle), marking/underlining/circling an element via target_element_id (plus target_text " +
				"for a specific word), or connecting elements via start_element_id/end_element_id. circle is an " +
				"ellipse with one diameter (its width, else its height); regular_polygon needs sides 3-8 and is " +
				"equal-sided too, so it takes one diameter. angle needs angle_degrees (1-180) between its two " +
				"sides and takes one diameter too; orientation_degrees says which way the first side points " +
				"(0 = right, 90 = up, growing counter-clockwise) and its label is the angle text such as θ " +
				"placed by the arc, or by the small square marker a right angle gets instead of an arc. " +
				"line and arrow take signed width/height " +
				"deltas: 0 draws a true horizontal or vertical stroke and a negative value draws it the other " +
				"way, while every other shape needs positive width and height. label is text centred inside a " +
				"shape; vertex_labels names the vertices of that same shape, in its own order: rectangle TL/TR/BR/BL " +
				"(top-left, top-right, bottom-right, bottom-left), diamond top/right/bottom/left, triangle " +
				"top/bottom-right/bottom-left, right_triangle top-left/bottom-right/bottom-left (right angle " +
				"at the bottom-left), scalene_triangle apex/bottom-right/bottom-left, parallelogram and " +
				"trapezium top-left/top-right/bottom-right/bottom-left, regular_polygon clockwise from the top, " +
				"angle exactly three in [A, B, C] order where B is the vertex both sides share, A sits on the " +
				"first side and C on the second, with \"\" to skip a vertex. Rectangle ABCD or diamond ABCD is one " +
				"shape with vertex_labels=[\"A\",\"B\",\"C\",\"D\"], a triangle with A at the apex, B bottom-right " +
				"and C bottom-left with [\"A\",\"B\",\"C\"], " +
				"never marker circles, ellipses, extra shapes or separate anchored labels for the corners. " +
				"Omit x/y for automatic placement." +
				whiteboardGroupResultDesc,
			InputSchema: objectSchema(map[string]any{
				"shapes": arrayProp("The shapes to draw.", objectSchema(map[string]any{
					"type":                enumProp("Shape type.", "rectangle", "ellipse", "circle", "diamond", "triangle", "arrow", "line", "right_triangle", "scalene_triangle", "parallelogram", "trapezium", "regular_polygon", "angle"),
					"label":               stringProp("Text centred inside the shape; for an angle it is the angle text (θ) placed by the arc.", 120),
					"sides":               intProp("Vertex count of a regular_polygon (required for it, ignored otherwise); equal sides clockwise from the top.", 3, 8),
					"angle_degrees":       map[string]any{"type": "number", "minimum": 1, "maximum": 180, "description": "Angle between the two sides of an angle shape in degrees (required for it, ignored otherwise)."},
					"orientation_degrees": map[string]any{"type": "number", "description": "Direction the first side of an angle points to, in degrees: 0 = right, 90 = up, growing counter-clockwise. Defaults to 0."},
					"vertex_labels":       arrayProp(whiteboardVertexLabelsPropDesc, stringProp("One vertex label; \"\" skips it.", 24), 3, 8),
					"x":                   map[string]any{"type": "number"},
					"y":                   map[string]any{"type": "number"},
					"width":               map[string]any{"type": "number", "minimum": -2000, "maximum": 2000, "description": whiteboardShapeSizePropDesc},
					"height":              map[string]any{"type": "number", "minimum": -2000, "maximum": 2000, "description": whiteboardShapeSizePropDesc},
					"stroke_color":        enumProp("Stroke colour (black for teaching; red for correction marks).", "black", "blue", "red", "green", "orange", "violet"),
					"background_color":    enumProp("Fill colour.", "transparent", "white", "yellow", "green", "blue", "red"),
					"fill_style":          enumProp("Fill style.", "hachure", "cross-hatch", "solid"),
					"stroke_width":        intProp("Stroke width.", 1, 4),
					"target_element_id":   stringProp("Element to wrap or mark instead of x/y/width/height.", 120),
					"target_text":         stringProp("Word or phrase inside target_element_id to underline, circle or box.", 120),
					"padding":             map[string]any{"type": "number", "minimum": 4, "maximum": 64},
					"start_element_id":    stringProp("For arrows and lines: bind the start to this element.", 120),
					"end_element_id":      stringProp("For arrows and lines: bind the end to this element.", 120),
					"layout":              enumProp(whiteboardLayoutPropDesc, "free_space", "inside_element", "below_element", "above_element", "right_of_element", "left_of_element", "page_center"),
					"anchor_element_id":   stringProp(whiteboardAnchorPropDesc, 120),
				}, "type"), 1, 8),
				"expected_user_wait_seconds": expectedUserWaitProp(),
			}, "shapes"),
		},
		Prepare: prepare,
	})

	reg.Register(&Tool{
		Kind: ToolKindClient,
		Spec: &insights.MCPToolSpec{
			Name: ToolWhiteboardDrawGraph,
			Description: "The ONLY tool for a coordinate plane: x/y axes, grid, ticks, plotted functions/" +
				"polylines, and labelled points such as A(2,3). Pass mathematical coordinates, never pixels: " +
				"x_min/x_max/y_min/y_max define the domain, series carry [x, y] point pairs, and markers carry " +
				"single points with an optional label. Sample every function yourself — no expression is " +
				"evaluated for you — and keep every point inside the declared domain. Axes alone are valid " +
				"(no series or markers). Not for network/flow diagrams (whiteboard_draw_diagram), categorical " +
				"bar/line/pie charts (whiteboard_draw_chart), or pictures; never assemble axes or curves out " +
				"of whiteboard_draw_shapes lines, whiteboard_draw_freehand_svg or whiteboard_write_content." +
				whiteboardGroupResultDesc,
			InputSchema: objectSchema(map[string]any{
				"x_min":        map[string]any{"type": "number", "description": "Left end of the x domain (must be less than x_max)."},
				"x_max":        map[string]any{"type": "number", "description": "Right end of the x domain."},
				"y_min":        map[string]any{"type": "number", "description": "Bottom end of the y domain (must be less than y_max)."},
				"y_max":        map[string]any{"type": "number", "description": "Top end of the y domain."},
				"x_tick_step":  map[string]any{"type": "number", "exclusiveMinimum": 0, "description": "Optional spacing between x ticks; the client raises a step that would crowd the axis and picks a readable 1/2/5 step when omitted."},
				"y_tick_step":  map[string]any{"type": "number", "exclusiveMinimum": 0, "description": "Optional spacing between y ticks; the client raises a step that would crowd the axis and picks a readable 1/2/5 step when omitted."},
				"show_grid":    boolProp("Draw the grid behind the axes. Defaults to true."),
				"x_axis_label": stringProp(`Name written at the end of the x axis; defaults to "x".`, 24),
				"y_axis_label": stringProp(`Name written at the top of the y axis; defaults to "y".`, 24),
				"series": arrayProp("Plotted functions/polylines in drawing order (1-4).", objectSchema(map[string]any{
					"points":       arrayProp("Ordinate pairs [x, y] in drawing order (max 200).", map[string]any{"type": "array", "items": map[string]any{"type": "number"}, "minItems": 2, "maxItems": 2}, 1, 200),
					"label":        stringProp("Legend text for this line.", 40),
					"stroke_color": enumProp("Line colour.", "black", "blue", "red", "green", "orange", "violet"),
					"show_points":  boolProp("Also draw a small dot on each sample. Defaults to false."),
				}, "points"), 1, 4),
				"markers": arrayProp("Standalone labelled points such as A(2,3) (1-12).", objectSchema(map[string]any{
					"x":            map[string]any{"type": "number", "description": "Mathematical x of the point."},
					"y":            map[string]any{"type": "number", "description": "Mathematical y of the point."},
					"label":        stringProp(`Text beside the point, e.g. "A(2,3)".`, 24),
					"stroke_color": enumProp("Marker colour.", "black", "blue", "red", "green", "orange", "violet"),
				}, "x", "y"), 1, 12),
				"width":                      map[string]any{"type": "number", "minimum": 200, "maximum": 1600, "description": "Plane width in pixels; the client scales it down to the printable page."},
				"height":                     map[string]any{"type": "number", "minimum": 160, "maximum": 1600, "description": "Plane height in pixels; the client scales it down to the printable page."},
				"x":                          map[string]any{"type": "number", "description": whiteboardWriteXYPropDesc},
				"y":                          map[string]any{"type": "number", "description": whiteboardWriteXYPropDesc},
				"layout":                     enumProp(whiteboardLayoutPropDesc, "free_space", "inside_element", "below_element", "above_element", "right_of_element", "left_of_element", "page_center"),
				"anchor_element_id":          stringProp(whiteboardAnchorPropDesc, 120),
				"expected_user_wait_seconds": expectedUserWaitProp(),
			}, "x_min", "x_max", "y_min", "y_max"),
		},
		Prepare: prepare,
	})

	reg.Register(&Tool{
		Kind: ToolKindClient,
		Spec: &insights.MCPToolSpec{
			Name: ToolWhiteboardDrawChart,
			Description: "The ONLY tool for a categorical data chart of one data series: a vertical bar chart, " +
				"a categorical line chart, or a pie chart of parts of one whole. Pass chart_type (\"bar\", " +
				"\"line\" or \"pie\") and data = 2-12 { label, value } entries in display order — never pixel " +
				"coordinates, axes, tick values, bar sizes or slice angles, because the client owns the axes, " +
				"the readable ticks, the proportions and the placement. Bars stand on a zero baseline and may " +
				"be negative; a line chart connects the category centres in order and scales to the data. A pie " +
				"takes values of zero or more that do not all vanish: it starts at 12 o'clock, runs clockwise in " +
				"input order, uses its own fixed category colours (color is ignored) and prints every category in " +
				"a legend with its value and share, so never label the slices yourself. x_axis_label, " +
				"y_axis_label and show_grid belong to bar and line charts only. Use whiteboard_draw_graph for a " +
				"mathematical coordinate plane or a function, whiteboard_draw_diagram for Mermaid diagrams such " +
				"as flowcharts, mind maps and timelines, and whiteboard_draw_shapes for geometry." +
				whiteboardGroupResultDesc,
			InputSchema: objectSchema(map[string]any{
				"chart_type": enumProp(`Chart type: "bar" for vertical bars on a zero baseline, "line" for a categorical line, "pie" for parts of one whole.`, "bar", "line", "pie"),
				"data": arrayProp("Categories in display order (2-12).", objectSchema(map[string]any{
					"label": stringProp("Short category name: under the axis, or in the pie legend.", 40),
					"value": map[string]any{"type": "number", "description": "Value of the category; negative values are allowed for bars and lines, a pie needs zero or more."},
				}, "label", "value"), 2, 12),
				"title":                      stringProp("Title above the chart.", 80),
				"x_axis_label":               stringProp("Bar and line charts: name under the category axis (for example the unit).", 40),
				"y_axis_label":               stringProp("Bar and line charts: name above the value axis.", 40),
				"show_values":                boolProp("Print each value: beside its bar or point, or in the pie legend. Defaults to true for bars and pies, false for lines."),
				"show_percentages":           boolProp("Pie only: print each category's share of the whole in the legend, to one decimal and adding up to 100.0%. Defaults to true."),
				"show_grid":                  boolProp("Bar and line charts: draw the horizontal grid behind the marks. Defaults to true."),
				"color":                      enumProp("Colour of the bars or the line; a pie uses its own fixed category colours, so this is ignored.", "black", "blue", "red", "green", "orange", "violet"),
				"width":                      map[string]any{"type": "number", "minimum": 200, "maximum": 1600, "description": "Chart width in pixels; the client scales it down to the printable page."},
				"height":                     map[string]any{"type": "number", "minimum": 160, "maximum": 1600, "description": "Chart height in pixels; the client scales it down to the printable page."},
				"x":                          map[string]any{"type": "number", "description": whiteboardWriteXYPropDesc},
				"y":                          map[string]any{"type": "number", "description": whiteboardWriteXYPropDesc},
				"layout":                     enumProp(whiteboardLayoutPropDesc, "free_space", "inside_element", "below_element", "above_element", "right_of_element", "left_of_element", "page_center"),
				"anchor_element_id":          stringProp(whiteboardAnchorPropDesc, 120),
				"expected_user_wait_seconds": expectedUserWaitProp(),
			}, "chart_type", "data"),
		},
		Prepare: prepare,
	})

	reg.Register(&Tool{
		Kind:    ToolKindClient,
		Timeout: animatedClientToolTimeout,
		Spec: &insights.MCPToolSpec{
			Name: ToolWhiteboardDrawFreehandSVG,
			Description: "Draw an illustration or icon from complete SVG markup (never use for basic geometric " +
				"shapes or text — use whiteboard_draw_shapes or whiteboard_write_content). Defaults to " +
				"render_as=\"image\"; pass layout=\"inside_element\" (or beside/above/below) with anchor_element_id to " +
				"place relative to an existing element. Omit x/y for automatic placement." + whiteboardGroupResultDesc,
			InputSchema: objectSchema(map[string]any{
				"svg":                        stringProp("Complete SVG markup (path, line, polyline, polygon, circle, ellipse, rect, text, g).", 6000),
				"render_as":                  enumProp("'image' (default): the full SVG as one clean vector image; 'strokes': animated hand-drawn strokes.", "image", "strokes"),
				"x":                          map[string]any{"type": "number"},
				"y":                          map[string]any{"type": "number"},
				"width":                      map[string]any{"type": "number", "minimum": 40, "maximum": 1200},
				"height":                     map[string]any{"type": "number", "minimum": 40, "maximum": 1200},
				"layout":                     enumProp(whiteboardLayoutPropDesc, "free_space", "inside_element", "below_element", "above_element", "right_of_element", "left_of_element", "page_center"),
				"anchor_element_id":          stringProp(whiteboardAnchorPropDesc, 120),
				"animate":                    boolProp("Only for render_as=strokes: animate the strokes while drawing."),
				"stroke_color":               enumProp("Stroke colour (black for teaching; red for corrections).", "black", "blue", "red", "green", "orange", "violet"),
				"stroke_width":               intProp("Stroke width.", 1, 4),
				"label":                      stringProp("Label below the drawing.", 120),
				"expected_user_wait_seconds": expectedUserWaitProp(),
			}, "svg"),
		},
		Prepare: prepare,
	})

	reg.Register(&Tool{
		Kind: ToolKindClient,
		Spec: &insights.MCPToolSpec{
			Name: ToolWhiteboardDrawDiagram,
			Description: "PRIMARY whiteboard drawing tool for structured visuals (flowchart, sequenceDiagram, " +
				"classDiagram, stateDiagram-v2, erDiagram, gantt, quadrantChart, timeline, mindmap). " +
				"Flowcharts/sequence/class become native shapes; gantt, quadrantChart, timeline and others are " +
				"inserted as an image. Pass raw Mermaid only (no fences, Unicode math instead of LaTeX) and omit " +
				"x/y for automatic placement." + whiteboardGroupResultDesc,
			InputSchema: objectSchema(map[string]any{
				"mermaid":                    stringProp("Raw Mermaid markup (no fences).", 4000),
				"x":                          map[string]any{"type": "number"},
				"y":                          map[string]any{"type": "number"},
				"scale":                      map[string]any{"type": "number", "minimum": 0.3, "maximum": 2.0},
				"layout":                     enumProp(whiteboardLayoutPropDesc, "free_space", "inside_element", "below_element", "above_element", "right_of_element", "left_of_element", "page_center"),
				"anchor_element_id":          stringProp(whiteboardAnchorPropDesc, 120),
				"expected_user_wait_seconds": expectedUserWaitProp(),
			}, "mermaid"),
		},
		Prepare: prepare,
	})

	reg.Register(&Tool{
		Kind:    ToolKindClient,
		Timeout: animatedClientToolTimeout,
		Spec: &insights.MCPToolSpec{
			Name: ToolWhiteboardLaserPoint,
			Description: "Move a laser/cursor pointer along a path or circle target_element_id to draw attention while " +
				"speaking.",
			InputSchema: objectSchema(map[string]any{
				"motion": objectSchema(map[string]any{
					"kind":              enumProp("Motion kind.", "point", "path", "circle_element"),
					"x":                 map[string]any{"type": "number"},
					"y":                 map[string]any{"type": "number"},
					"path":              arrayProp("Path points.", objectSchema(map[string]any{"x": map[string]any{"type": "number"}, "y": map[string]any{"type": "number"}}, "x", "y"), 0, 12),
					"target_element_id": stringProp("Element to circle.", 120),
				}, "kind"),
				"duration_ms": intProp("Animation duration (ms).", 200, 8000),
				"hold_ms":     intProp("How long the pointer stays visible.", 0, 5000),
				"tool":        enumProp("Pointer tool.", "laser", "pointer"),
			}, "motion"),
		},
		Prepare: prepare,
	})

	reg.Register(&Tool{
		Kind: ToolKindClient,
		Spec: &insights.MCPToolSpec{
			Name: ToolWhiteboardManageBoard,
			Description: "Manage the whiteboard: clear_board (confirm=true), switch_page, switch_office_file, " +
				"zoom_to_elements, undo_last_agent_action, unlock_board (ONLY when it is the participant's turn to " +
				"draw), lock_board (view-only), or close_board.",
			InputSchema: objectSchema(map[string]any{
				"action":                     enumProp("The board action.", "clear_board", "switch_page", "switch_office_file", "zoom_to_elements", "undo_last_agent_action", "unlock_board", "lock_board", "close_board"),
				"page":                       minIntProp("Page to switch to.", 1),
				"file_id":                    stringProp("Office file id to switch to.", 120),
				"element_ids":                arrayProp("Elements to zoom to.", stringProp("", 120), 0, 50),
				"confirm":                    boolProp("Must be true for clear_board."),
				"expected_user_wait_seconds": expectedUserWaitProp(),
			}, "action"),
		},
		Prepare: prepareManageBoard(deps),
	})

	// Metadata-only inspection works even when vision capture is disabled: the
	// client then sends the element metadata without any WebP image bytes.
	reg.Register(&Tool{
		Kind: ToolKindClient,
		Spec: &insights.MCPToolSpec{
			Name: ToolWhiteboardCaptureSnapshot,
			Description: "Read whiteboard element metadata (ids, types, text, coordinates, word spans) and optional " +
				"image. Use scope=\"viewport\" (default) or \"full_canvas\", and include_image=false by default (true " +
				"only for freehand sketches; image is never sent alone).",
			InputSchema: objectSchema(map[string]any{
				"scope":         enumProp("Which part of the whiteboard to inspect.", "viewport", "full_canvas"),
				"include_image": boolProp("Also attach a WebP image next to the metadata. Defaults to false."),
				"reason":        enumProp("Why the snapshot is taken.", "tool_request", "page_change"),
				"max_edge_px":   intProp("Max image edge (px) when include_image is true.", 512, 1600),
			}),
		},
		Prepare: prepare,
	})
}
