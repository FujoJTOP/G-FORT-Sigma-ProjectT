extends Node3D

# G-FORT-Sigma Milestone AM — Live Godot 4.7.2 Vulkan Forward+ PBR + Native Jolt Physics 3D
# Unified Dual-Kernel Server supporting:
#   1. Mobile Base + Bimanual Dual-Arm 13-DOF Manipulator across 2-Zone Lab Room (`AM1`, Gate 3)
#   2. 12-Bead Physical Granular Pile Heavy-Contact Manipulation (`AM2`)
#   3. Single-Arm Deformable-Cable / Frustum PBR Workbench for N=6 Scene-Clustered P2-IGN (`AM3`)
#
# Exact right-handed coordinate isometry (det(C) = +1):
#   MuJoCo (X_mj, Y_mj, Z_mj [Z-up]) <-> Godot (X_gd = X_mj, Y_gd = Z_mj, Z_gd = -Y_mj)

var _server: TCPServer = TCPServer.new()
var _peer: StreamPeerTCP = null
var _port: int = 58742
var _sync_nodes: Dictionary = {}
var _viewports: Dictionary = {}

var _sun_light: DirectionalLight3D = null
var _fill_light: OmniLight3D = null
var _world_env: WorldEnvironment = null
var _mj_sync_root: Node3D = null
var _jolt_gate_body: RigidBody3D = null
var _jolt_step_count: int = 0

var _pending_req: Dictionary = {}
var _pending_wait_frames: int = 0

var _mat_table_wood: StandardMaterial3D = null
var _mat_metal_arm: StandardMaterial3D = null
var _mat_metal_arm2: StandardMaterial3D = null
var _mat_dark_joint: StandardMaterial3D = null
var _mat_chassis_slate: StandardMaterial3D = null
var _mat_puck_silver: StandardMaterial3D = null
var _mat_decoy_silver: StandardMaterial3D = null
var _mat_tray_slate: StandardMaterial3D = null
var _mat_hazard_steel: StandardMaterial3D = null
var _mat_cable_braid: StandardMaterial3D = null
var _mat_bead_steel: StandardMaterial3D = null
var _mat_handoff_alum: StandardMaterial3D = null
var _mat_glass: StandardMaterial3D = null
var _mat_room_wall: StandardMaterial3D = null
var _mat_room_floor: StandardMaterial3D = null
var _mat_cabinet_wood: StandardMaterial3D = null


func _ready() -> void:
	for arg in OS.get_cmdline_user_args():
		if arg.begins_with("--port="):
			_port = int(arg.substr(7))
	Engine.max_fps = 0
	_build_materials()
	_build_room_and_lighting()
	_build_jolt_side_cabinet()
	_build_mujoco_mirror_rigs()
	_build_cameras()

	var err := _server.listen(_port, "127.0.0.1")
	if err != OK:
		push_error("[GFORT-AM] Failed to listen on port %d (err=%d)" % [_port, err])
		get_tree().quit(2)
		return
	print("[GFORT-AM] Ready | Godot=%s | Physics=%s | Renderer=%s | Port=%d" % [
		Engine.get_version_info().get("string", "unknown"),
		ProjectSettings.get_setting("physics/3d/physics_engine", "unknown"),
		RenderingServer.get_video_adapter_name(),
		_port
	])


func _make_wood_texture() -> ImageTexture:
	var w := 256
	var h := 256
	var img := Image.create(w, h, false, Image.FORMAT_RGB8)
	for y in range(h):
		for x in range(w):
			var fx := float(x) / float(w)
			var fy := float(y) / float(h)
			var grain := sin((fx * 28.0 + sin(fy * 6.28318 * 2.0) * 0.6) * 6.28318) * 0.5 + 0.5
			var fine := sin((fx * 96.0 + fy * 12.0) * 6.28318) * 0.5 + 0.5
			var knot := exp(-((fx - 0.32) * (fx - 0.32) + (fy - 0.64) * (fy - 0.64)) * 38.0)
			var t := clampf(0.55 * grain + 0.25 * fine - 0.18 * knot, 0.0, 1.0)
			var r := clampf(0.41 + 0.12 * t, 0.0, 1.0)
			var g := clampf(0.39 + 0.11 * t, 0.0, 1.0)
			var b := clampf(0.36 + 0.10 * t, 0.0, 1.0)
			img.set_pixel(x, y, Color(r, g, b))
	return ImageTexture.create_from_image(img)


func _make_brushed_silver_texture() -> ImageTexture:
	var w := 128
	var h := 128
	var img := Image.create(w, h, false, Image.FORMAT_RGB8)
	for y in range(h):
		for x in range(w):
			var c := ((x / 12) + (y / 12)) % 2
			var streak := sin(float(x) * 0.55) * 0.035 + sin(float(y) * 0.35) * 0.025
			var base := (0.76 if c == 0 else 0.56) + streak
			base = clampf(base, 0.25, 0.88)
			img.set_pixel(x, y, Color(base, base, base * 1.01))
	return ImageTexture.create_from_image(img)


func _make_tray_grid_texture() -> ImageTexture:
	var w := 128
	var h := 128
	var img := Image.create(w, h, false, Image.FORMAT_RGB8)
	for y in range(h):
		for x in range(w):
			var gx := (x % 8) < 2
			var gy := (y % 8) < 2
			var v := 0.13 if (gx or gy) else 0.33
			var micro := 0.02 * sin(float(x + y) * 0.7)
			v = clampf(v + micro, 0.08, 0.42)
			img.set_pixel(x, y, Color(v, v * 1.01, v * 1.02))
	return ImageTexture.create_from_image(img)


func _make_concrete_texture() -> ImageTexture:
	var w := 128
	var h := 128
	var img := Image.create(w, h, false, Image.FORMAT_RGB8)
	for y in range(h):
		for x in range(w):
			var n := sin(float(x) * 0.23) * cos(float(y) * 0.19) * 0.04 + sin(float(x * 3 + y * 5) * 0.11) * 0.025
			var v := clampf(0.32 + n, 0.18, 0.48)
			img.set_pixel(x, y, Color(v, v, v * 1.01))
	return ImageTexture.create_from_image(img)


func _build_materials() -> void:
	_mat_table_wood = StandardMaterial3D.new()
	_mat_table_wood.albedo_texture = _make_wood_texture()
	_mat_table_wood.roughness = 0.66
	_mat_table_wood.metallic = 0.04
	_mat_table_wood.uv1_scale = Vector3(2.2, 2.2, 2.2)

	_mat_metal_arm = StandardMaterial3D.new()
	_mat_metal_arm.albedo_color = Color(0.56, 0.58, 0.61)
	_mat_metal_arm.metallic = 0.72
	_mat_metal_arm.roughness = 0.28

	_mat_metal_arm2 = StandardMaterial3D.new()
	_mat_metal_arm2.albedo_color = Color(0.42, 0.44, 0.47)
	_mat_metal_arm2.metallic = 0.68
	_mat_metal_arm2.roughness = 0.34

	_mat_dark_joint = StandardMaterial3D.new()
	_mat_dark_joint.albedo_color = Color(0.20, 0.21, 0.23)
	_mat_dark_joint.metallic = 0.35
	_mat_dark_joint.roughness = 0.52

	_mat_chassis_slate = StandardMaterial3D.new()
	_mat_chassis_slate.albedo_color = Color(0.28, 0.30, 0.33)
	_mat_chassis_slate.metallic = 0.52
	_mat_chassis_slate.roughness = 0.40

	_mat_puck_silver = StandardMaterial3D.new()
	_mat_puck_silver.albedo_texture = _make_brushed_silver_texture()
	_mat_puck_silver.metallic = 0.35
	_mat_puck_silver.roughness = 0.46
	_mat_puck_silver.uv1_scale = Vector3(1.5, 1.5, 1.5)

	_mat_decoy_silver = StandardMaterial3D.new()
	_mat_decoy_silver.albedo_texture = _make_brushed_silver_texture()
	_mat_decoy_silver.metallic = 0.35
	_mat_decoy_silver.roughness = 0.46
	_mat_decoy_silver.uv1_scale = Vector3(1.5, 1.5, 1.5)

	_mat_tray_slate = StandardMaterial3D.new()
	_mat_tray_slate.albedo_texture = _make_tray_grid_texture()
	_mat_tray_slate.metallic = 0.24
	_mat_tray_slate.roughness = 0.58
	_mat_tray_slate.uv1_triplanar = true
	_mat_tray_slate.uv1_scale = Vector3(6.5, 6.5, 6.5)

	_mat_hazard_steel = StandardMaterial3D.new()
	_mat_hazard_steel.albedo_color = Color(0.004, 0.004, 0.004)
	_mat_hazard_steel.metallic = 0.0
	_mat_hazard_steel.roughness = 1.0
	_mat_hazard_steel.specular_mode = BaseMaterial3D.SPECULAR_DISABLED

	_mat_cable_braid = StandardMaterial3D.new()
	_mat_cable_braid.albedo_color = Color(0.26, 0.27, 0.29)
	_mat_cable_braid.metallic = 0.15
	_mat_cable_braid.roughness = 0.65

	_mat_bead_steel = StandardMaterial3D.new()
	_mat_bead_steel.albedo_color = Color(0.74, 0.76, 0.79)
	_mat_bead_steel.metallic = 0.78
	_mat_bead_steel.roughness = 0.22

	_mat_handoff_alum = StandardMaterial3D.new()
	_mat_handoff_alum.albedo_texture = _make_brushed_silver_texture()
	_mat_handoff_alum.metallic = 0.45
	_mat_handoff_alum.roughness = 0.36

	_mat_glass = StandardMaterial3D.new()
	_mat_glass.albedo_color = Color(0.86, 0.90, 0.92, 0.28)
	_mat_glass.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	_mat_glass.roughness = 0.08
	_mat_glass.metallic = 0.12
	_mat_glass.cull_mode = BaseMaterial3D.CULL_DISABLED

	_mat_room_wall = StandardMaterial3D.new()
	_mat_room_wall.albedo_texture = _make_concrete_texture()
	_mat_room_wall.roughness = 0.88
	_mat_room_wall.uv1_scale = Vector3(4.0, 2.0, 1.0)

	_mat_room_floor = StandardMaterial3D.new()
	_mat_room_floor.albedo_color = Color(0.18, 0.19, 0.21)
	_mat_room_floor.roughness = 0.78

	_mat_cabinet_wood = StandardMaterial3D.new()
	_mat_cabinet_wood.albedo_color = Color(0.38, 0.33, 0.28)
	_mat_cabinet_wood.roughness = 0.62


func _make_box(hx: float, hy: float, hz: float) -> BoxMesh:
	var m := BoxMesh.new()
	m.size = Vector3(hx * 2.0, hz * 2.0, hy * 2.0)
	return m


func _make_sphere(r: float) -> SphereMesh:
	var m := SphereMesh.new()
	m.radius = r
	m.height = r * 2.0
	m.radial_segments = 20
	m.rings = 12
	return m


func _make_cylinder(r: float, half_len: float) -> CylinderMesh:
	var m := CylinderMesh.new()
	m.top_radius = r
	m.bottom_radius = r
	m.height = half_len * 2.0
	m.radial_segments = 24
	return m


func _make_capsule(r: float, half_len: float) -> CapsuleMesh:
	var m := CapsuleMesh.new()
	m.radius = r
	m.height = (half_len + r) * 2.0
	m.radial_segments = 18
	m.rings = 8
	return m


func _mj_pos_to_gd(p: Array) -> Vector3:
	return Vector3(float(p[0]), float(p[2]), -float(p[1]))


func _mj_mat_to_gd_basis(mat: Array) -> Basis:
	var m00 := float(mat[0]); var m01 := float(mat[1]); var m02 := float(mat[2])
	var m10 := float(mat[3]); var m11 := float(mat[4]); var m12 := float(mat[5])
	var m20 := float(mat[6]); var m21 := float(mat[7]); var m22 := float(mat[8])
	var col_x := Vector3(m00, m20, -m10)
	var col_y := Vector3(m02, m22, -m12)
	var col_z := Vector3(-m01, -m21, m11)
	return Basis(col_x, col_y, col_z).orthonormalized()


func _build_room_and_lighting() -> void:
	_world_env = WorldEnvironment.new()
	var env := Environment.new()
	var sky := Sky.new()
	var sky_mat := ProceduralSkyMaterial.new()
	sky_mat.sky_top_color = Color(0.28, 0.30, 0.34)
	sky_mat.sky_horizon_color = Color(0.44, 0.45, 0.47)
	sky_mat.ground_bottom_color = Color(0.14, 0.14, 0.16)
	sky_mat.ground_horizon_color = Color(0.28, 0.28, 0.30)
	sky.sky_material = sky_mat
	env.background_mode = Environment.BG_SKY
	env.sky = sky
	env.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	env.ambient_light_color = Color(0.48, 0.48, 0.49)
	env.ambient_light_energy = 0.56
	env.tonemap_mode = Environment.TONE_MAPPER_FILMIC
	env.tonemap_exposure = 0.84
	env.tonemap_white = 2.8
	env.ssao_enabled = true
	env.ssao_radius = 0.30
	env.ssao_intensity = 1.0
	_world_env.environment = env
	add_child(_world_env)

	_sun_light = DirectionalLight3D.new()
	_sun_light.light_color = Color(1.0, 0.98, 0.96)
	_sun_light.light_energy = 1.35
	_sun_light.shadow_enabled = true
	_sun_light.shadow_blur = 1.5
	_sun_light.directional_shadow_max_distance = 10.0
	_sun_light.look_at_from_position(Vector3(1.6, 2.9, 1.4), Vector3(0.0, 0.20, 0.0), Vector3.UP)
	add_child(_sun_light)

	_fill_light = OmniLight3D.new()
	_fill_light.position = Vector3(-0.65, 2.10, 0.55)
	_fill_light.light_color = Color(0.95, 0.96, 1.0)
	_fill_light.light_energy = 0.46
	_fill_light.omni_range = 8.5
	_fill_light.shadow_enabled = false
	add_child(_fill_light)

	var floor_mi := MeshInstance3D.new()
	var floor_m := BoxMesh.new()
	floor_m.size = Vector3(8.0, 0.04, 8.0)
	floor_mi.mesh = floor_m
	floor_mi.material_override = _mat_room_floor
	floor_mi.position = Vector3(0.0, -0.02, 0.0)
	add_child(floor_mi)

	var back_wall := MeshInstance3D.new()
	var bw_m := BoxMesh.new()
	bw_m.size = Vector3(8.0, 3.2, 0.10)
	back_wall.mesh = bw_m
	back_wall.material_override = _mat_room_wall
	back_wall.position = Vector3(0.0, 1.5, -2.2)
	add_child(back_wall)

	var left_wall := MeshInstance3D.new()
	var lw_m := BoxMesh.new()
	lw_m.size = Vector3(0.10, 3.2, 8.0)
	left_wall.mesh = lw_m
	left_wall.material_override = _mat_room_wall
	left_wall.position = Vector3(-2.6, 1.5, 0.0)
	add_child(left_wall)

	# Standard Workbench (synced/hidden via `main_table_visual` so AM1 two-zone arena can toggle it!)
	var tbl_node := Node3D.new()
	tbl_node.name = "main_table_visual"
	var table_top := MeshInstance3D.new()
	table_top.mesh = _make_box(0.56, 0.46, 0.025)
	table_top.material_override = _mat_table_wood
	table_top.position = Vector3(0.0, 0.175, 0.0)
	tbl_node.add_child(table_top)
	for lx in [-0.50, 0.50]:
		for lz in [-0.40, 0.40]:
			var leg := MeshInstance3D.new()
			leg.mesh = _make_box(0.026, 0.026, 0.075)
			leg.material_override = _mat_dark_joint
			leg.position = Vector3(lx, 0.075, lz)
			tbl_node.add_child(leg)
	add_child(tbl_node)
	_sync_nodes["main_table_visual"] = tbl_node


func _build_jolt_side_cabinet() -> void:
	var jolt_root := Node3D.new()
	jolt_root.name = "JoltSideCabinet"
	add_child(jolt_root)

	var post_body := StaticBody3D.new()
	var post_col := CollisionShape3D.new()
	var post_box := BoxShape3D.new()
	post_box.size = Vector3(0.025, 0.22, 0.025)
	post_col.shape = post_box
	post_body.add_child(post_col)
	var post_mi := MeshInstance3D.new()
	var post_m := BoxMesh.new()
	post_m.size = Vector3(0.025, 0.22, 0.025)
	post_mi.mesh = post_m
	post_mi.material_override = _mat_dark_joint
	post_body.add_child(post_mi)
	post_body.position = Vector3(-0.39, 0.31, -0.34)
	jolt_root.add_child(post_body)

	_jolt_gate_body = RigidBody3D.new()
	_jolt_gate_body.mass = 0.65
	_jolt_gate_body.angular_damp = 2.0
	_jolt_gate_body.position = Vector3(-0.32, 0.32, -0.34)
	var dcol := CollisionShape3D.new()
	var dshape := BoxShape3D.new()
	dshape.size = Vector3(0.14, 0.18, 0.018)
	dcol.shape = dshape
	_jolt_gate_body.add_child(dcol)
	var dmi := MeshInstance3D.new()
	var dm := BoxMesh.new()
	dm.size = Vector3(0.14, 0.18, 0.018)
	dmi.mesh = dm
	dmi.material_override = _mat_cabinet_wood
	_jolt_gate_body.add_child(dmi)
	jolt_root.add_child(_jolt_gate_body)

	var hinge := HingeJoint3D.new()
	hinge.position = Vector3(-0.39, 0.32, -0.34)
	hinge.rotation_degrees = Vector3(90.0, 0.0, 0.0)
	hinge.node_a = post_body.get_path()
	hinge.node_b = _jolt_gate_body.get_path()
	hinge.set_flag(HingeJoint3D.FLAG_USE_LIMIT, true)
	hinge.set_param(HingeJoint3D.PARAM_LIMIT_LOWER, deg_to_rad(-95.0))
	hinge.set_param(HingeJoint3D.PARAM_LIMIT_UPPER, deg_to_rad(10.0))
	jolt_root.add_child(hinge)


func _create_sync_node(gname: String, mesh: Mesh, mat: Material, cast_shadow: bool = true, start_visible: bool = false) -> Node3D:
	var holder := Node3D.new()
	holder.name = gname
	holder.visible = start_visible
	var mi := MeshInstance3D.new()
	mi.mesh = mesh
	mi.material_override = mat
	mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_ON if cast_shadow else GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	holder.add_child(mi)
	_mj_sync_root.add_child(holder)
	_sync_nodes[gname] = holder
	return holder


func _build_mujoco_mirror_rigs() -> void:
	_mj_sync_root = Node3D.new()
	_mj_sync_root.name = "MuJoCoContactSync"
	add_child(_mj_sync_root)

	# --- Rig A: Single-Arm 5-DOF Workbench (`AM2` Granular + `AM3` N=6 P2-IGN) ---
	_create_sync_node("pedestal_geom",  _make_cylinder(0.065, 0.050), _mat_dark_joint)
	_create_sync_node("turret_geom",    _make_cylinder(0.048, 0.040), _mat_dark_joint)
	_create_sync_node("upper_arm_geom", _make_capsule(0.026, 0.170),  _mat_metal_arm)
	_create_sync_node("elbow_cap",      _make_sphere(0.032),          _mat_dark_joint)
	_create_sync_node("forearm_geom",   _make_capsule(0.022, 0.160),  _mat_metal_arm2)
	_create_sync_node("wrist_cap",      _make_sphere(0.025),          _mat_dark_joint)
	_create_sync_node("g_housing",      _make_box(0.028, 0.050, 0.016), _mat_metal_arm2)
	_create_sync_node("g_lpad",         _make_box(0.024, 0.006, 0.028), _mat_metal_arm)
	_create_sync_node("g_rpad",         _make_box(0.024, 0.006, 0.028), _mat_metal_arm)

	_create_sync_node("block_geom",     _make_box(0.048, 0.048, 0.019), _mat_puck_silver, true)
	_create_sync_node("decoy_2d_patch", _make_box(0.048, 0.048, 0.00025), _mat_decoy_silver, false)

	var frustum := CylinderMesh.new()
	frustum.top_radius = 0.072 * sqrt(2.0)
	frustum.bottom_radius = 0.136 * sqrt(2.0)
	frustum.height = 0.010
	frustum.radial_segments = 4
	var tray_node := _create_sync_node("tray_base_geom", frustum, _mat_tray_slate, true)
	tray_node.get_child(0).rotation_degrees = Vector3(0.0, 45.0, 0.0)

	_create_sync_node("hazard_geom",    _make_sphere(0.044), _mat_hazard_steel, true)

	for ci in range(10):
		_create_sync_node("cable_seg_%d" % ci, _make_capsule(0.0038, 0.009), _mat_cable_braid, true)

	# --- Rig B: 12-Piece Granular Metallic Pebble Pile (`AM2`) ---
	for bi in range(12):
		_create_sync_node("bead_%d" % bi, _make_box(0.012, 0.012, 0.011), _mat_bead_steel, true)

	# --- Rig C: Mobile Base + Bimanual Dual-Arm 13-DOF Manipulator (`AM1` Gate 3) ---
	_create_sync_node("mobile_chassis_geom", _make_box(0.18, 0.14, 0.06), _mat_chassis_slate, true)
	_create_sync_node("mobile_mast_geom",    _make_cylinder(0.045, 0.18), _mat_dark_joint, true)
	_create_sync_node("mobile_torso_bar",    _make_box(0.24, 0.036, 0.036), _mat_metal_arm2, true)
	for side_prefix in ["L", "R"]:
		var arm_mat := _mat_metal_arm if side_prefix == "L" else _mat_metal_arm2
		_create_sync_node("%s_turret_geom" % side_prefix,    _make_cylinder(0.038, 0.030), _mat_dark_joint, true)
		_create_sync_node("%s_upper_arm_geom" % side_prefix, _make_capsule(0.022, 0.145),  arm_mat, true)
		_create_sync_node("%s_elbow_cap" % side_prefix,      _make_sphere(0.028),          _mat_dark_joint, true)
		_create_sync_node("%s_forearm_geom" % side_prefix,   _make_capsule(0.019, 0.135),  arm_mat, true)
		_create_sync_node("%s_wrist_cap" % side_prefix,      _make_sphere(0.022),          _mat_dark_joint, true)
		_create_sync_node("%s_g_housing" % side_prefix,      _make_box(0.024, 0.042, 0.014), _mat_dark_joint, true)
		_create_sync_node("%s_g_lpad" % side_prefix,         _make_box(0.020, 0.005, 0.024), arm_mat, true)
		_create_sync_node("%s_g_rpad" % side_prefix,         _make_box(0.020, 0.005, 0.024), arm_mat, true)

	_create_sync_node("zone_a_table_geom", _make_box(0.32, 0.28, 0.10), _mat_table_wood, true)
	_create_sync_node("zone_b_table_geom", _make_box(0.32, 0.28, 0.10), _mat_table_wood, true)
	_create_sync_node("zone_b_target_pad", _make_box(0.085, 0.085, 0.005), _mat_tray_slate, true)
	_create_sync_node("bimanual_lid_geom", _make_box(0.095, 0.065, 0.012), _mat_cabinet_wood, true)
	_create_sync_node("bimanual_lid_handle", _make_box(0.022, 0.014, 0.022), _mat_dark_joint, true)
	_create_sync_node("handoff_puck_geom", _make_box(0.032, 0.032, 0.018), _mat_handoff_alum, true)
	_create_sync_node("room_pillar_obs",   _make_cylinder(0.065, 0.25), _mat_dark_joint, true)


func _add_camera_vp(cname: String, size: Vector2i, fov_deg: float, pos: Vector3, target: Vector3, up_vec: Vector3) -> void:
	var vp := SubViewport.new()
	vp.name = "VP_" + cname
	vp.size = size
	vp.render_target_update_mode = SubViewport.UPDATE_ONCE
	vp.msaa_3d = Viewport.MSAA_2X
	vp.own_world_3d = false
	var cam := Camera3D.new()
	cam.fov = fov_deg
	cam.near = 0.05
	cam.far = 25.0
	cam.current = true
	vp.add_child(cam)
	add_child(vp)
	cam.look_at_from_position(pos, target, up_vec)
	_viewports[cname] = vp


func _build_cameras() -> void:
	_add_camera_vp("top",        Vector2i(320, 320), 46.0, Vector3( 0.00, 1.48, 0.00), Vector3( 0.00, 0.20, 0.00), Vector3(0.0, 0.0, -1.0))
	_add_camera_vp("stereo_L",   Vector2i(320, 320), 46.0, Vector3(-0.14, 1.48, 0.00), Vector3(-0.14, 0.20, 0.00), Vector3(0.0, 0.0, -1.0))
	_add_camera_vp("stereo_R",   Vector2i(320, 320), 46.0, Vector3( 0.14, 1.48, 0.00), Vector3( 0.14, 0.20, 0.00), Vector3(0.0, 0.0, -1.0))
	_add_camera_vp("side",       Vector2i(320, 320), 46.0, Vector3( 0.00, 0.46, 1.35), Vector3( 0.00, 0.46, 0.00), Vector3.UP)
	_add_camera_vp("persp",      Vector2i(400, 320), 44.0, Vector3( 0.72, 0.86, 1.06), Vector3(-0.10, 0.26, -0.10), Vector3.UP)
	# Wide panoramic cameras overlooking the 2-Zone Mobile Bimanual Arena (AM1 Gate 3)!
	_add_camera_vp("room_persp", Vector2i(400, 320), 46.0, Vector3(0.0, 1.25, 1.65), Vector3(0.0, 0.28, -0.05), Vector3.UP)
	_add_camera_vp("room_top",   Vector2i(320, 320), 54.0, Vector3(0.0, 1.95, 0.05), Vector3(0.0, 0.20, 0.05), Vector3(0.0, 0.0, -1.0))


func _apply_poses(poses: Dictionary) -> void:
	for k in poses.keys():
		if _sync_nodes.has(k):
			var entry: Dictionary = poses[k]
			var node: Node3D = _sync_nodes[k]
			node.visible = bool(entry.get("visible", true))
			if entry.has("pos"):
				var p: Array = entry["pos"]
				node.position = _mj_pos_to_gd(p)
			if entry.has("mat"):
				node.basis = _mj_mat_to_gd_basis(entry["mat"])


func _apply_lighting(light_scale: float, preset: String) -> void:
	var s := clampf(light_scale, 0.38, 1.30)
	if preset == "warm_dusk":
		_sun_light.light_color = Color(1.0, 0.91, 0.82)
		_sun_light.light_energy = 1.35 * s
		_sun_light.look_at_from_position(Vector3(1.8, 2.3, 1.5), Vector3(0.0, 0.20, 0.0), Vector3.UP)
		_fill_light.light_color = Color(0.88, 0.90, 0.96)
		_fill_light.light_energy = 0.44 * s
		_world_env.environment.ambient_light_color = Color(0.47, 0.45, 0.43)
		_world_env.environment.ambient_light_energy = 0.52 * s
	elif preset == "overcast_cool":
		_sun_light.light_color = Color(0.92, 0.96, 1.0)
		_sun_light.light_energy = 1.15 * s
		_sun_light.look_at_from_position(Vector3(0.4, 3.2, 0.8), Vector3(0.0, 0.20, 0.0), Vector3.UP)
		_fill_light.light_color = Color(0.92, 0.94, 0.98)
		_fill_light.light_energy = 0.58 * s
		_world_env.environment.ambient_light_color = Color(0.48, 0.50, 0.52)
		_world_env.environment.ambient_light_energy = 0.60 * s
	elif preset == "morning_side":
		_sun_light.light_color = Color(1.0, 0.96, 0.90)
		_sun_light.light_energy = 1.32 * s
		_sun_light.look_at_from_position(Vector3(-1.9, 2.2, 1.5), Vector3(0.0, 0.20, 0.0), Vector3.UP)
		_fill_light.light_color = Color(0.92, 0.94, 0.98)
		_fill_light.light_energy = 0.46 * s
		_world_env.environment.ambient_light_color = Color(0.48, 0.48, 0.49)
		_world_env.environment.ambient_light_energy = 0.54 * s
	elif preset == "dim_lab":
		_sun_light.light_color = Color(0.94, 0.95, 0.98)
		_sun_light.light_energy = 1.25 * s
		_sun_light.look_at_from_position(Vector3(1.2, 2.8, 1.2), Vector3(0.0, 0.20, 0.0), Vector3.UP)
		_fill_light.light_color = Color(0.90, 0.92, 0.96)
		_fill_light.light_energy = 0.40 * s
		_world_env.environment.ambient_light_color = Color(0.44, 0.45, 0.47)
		_world_env.environment.ambient_light_energy = 0.48 * s
	else:
		_sun_light.light_color = Color(1.0, 0.98, 0.96)
		_sun_light.light_energy = 1.35 * s
		_sun_light.look_at_from_position(Vector3(1.6, 2.9, 1.4), Vector3(0.0, 0.20, 0.0), Vector3.UP)
		_fill_light.light_color = Color(0.95, 0.96, 1.0)
		_fill_light.light_energy = 0.46 * s
		_world_env.environment.ambient_light_color = Color(0.48, 0.48, 0.49)
		_world_env.environment.ambient_light_energy = 0.56 * s


func _reset_jolt_zone() -> void:
	_jolt_step_count = 0
	if _jolt_gate_body != null:
		_jolt_gate_body.freeze = true
		_jolt_gate_body.linear_velocity = Vector3.ZERO
		_jolt_gate_body.angular_velocity = Vector3.ZERO
		_jolt_gate_body.global_position = Vector3(-0.32, 0.32, -0.34)
		_jolt_gate_body.global_rotation = Vector3.ZERO
		_jolt_gate_body.freeze = false


func _get_jolt_state() -> Dictionary:
	var yaw_deg := rad_to_deg(_jolt_gate_body.rotation.y) if _jolt_gate_body != null else 0.0
	return {"jolt_step_count": _jolt_step_count, "gate_yaw_deg": yaw_deg}


func _physics_process(_delta: float) -> void:
	_jolt_step_count += 1


func _send_frame(meta: Dictionary, blobs: Array) -> void:
	if _peer == null:
		return
	var blob_sizes: Array = []
	for b in blobs:
		blob_sizes.append(b.size())
	meta["blob_sizes"] = blob_sizes
	var json_bytes := JSON.stringify(meta).to_utf8_buffer()
	var hdr := PackedByteArray()
	hdr.resize(4)
	hdr.encode_u32(0, json_bytes.size())
	_peer.put_data(hdr)
	_peer.put_data(json_bytes)
	for b in blobs:
		_peer.put_data(b)


func _read_exact(n: int) -> PackedByteArray:
	var out := PackedByteArray()
	var t0 := Time.get_ticks_msec()
	while out.size() < n:
		_peer.poll()
		var avail := _peer.get_available_bytes()
		if avail > 0:
			var res := _peer.get_data(min(avail, n - out.size()))
			if res[0] != OK:
				return PackedByteArray()
			out.append_array(res[1])
		else:
			if Time.get_ticks_msec() - t0 > 5000:
				return PackedByteArray()
			OS.delay_usec(200)
	return out


func _trigger_cams(cam_names: Array) -> void:
	for cname in cam_names:
		if _viewports.has(cname):
			_viewports[cname].render_target_update_mode = SubViewport.UPDATE_ONCE


func _capture_cams(cam_names: Array) -> Dictionary:
	var blobs: Array = []
	var shapes: Dictionary = {}
	for cname in cam_names:
		if _viewports.has(cname):
			var img: Image = _viewports[cname].get_texture().get_image()
			if img.get_format() != Image.FORMAT_RGB8:
				img.convert(Image.FORMAT_RGB8)
			blobs.append(img.get_data())
			shapes[cname] = [img.get_height(), img.get_width(), 3]
	return {"blobs": blobs, "shapes": shapes}


func _process(_delta: float) -> void:
	if not _pending_req.is_empty():
		_pending_wait_frames -= 1
		if _pending_wait_frames == 1:
			_trigger_cams(_pending_req.get("cams", []))
		if _pending_wait_frames <= 0:
			var cams: Array = _pending_req.get("cams", [])
			var cap := _capture_cams(cams)
			_send_frame({"ok": true, "cams": cams, "cam_shapes": cap["shapes"], "jolt_state": _get_jolt_state()}, cap["blobs"])
			_pending_req = {}
		return

	if _server.is_connection_available():
		if _peer != null:
			_peer.disconnect_from_host()
		_peer = _server.take_connection()
		_peer.set_no_delay(true)

	if _peer == null:
		return
	_peer.poll()
	if _peer.get_status() != StreamPeerTCP.STATUS_CONNECTED:
		_peer = null
		return
	if _peer.get_available_bytes() < 4:
		return

	var hdr := _read_exact(4)
	if hdr.size() < 4:
		return
	var req_len := hdr.decode_u32(0)
	if req_len <= 0 or req_len > 16777216:
		return
	var payload := _read_exact(req_len)
	if payload.size() < req_len:
		return
	var parsed: Variant = JSON.parse_string(payload.get_string_from_utf8())
	if typeof(parsed) != TYPE_DICTIONARY:
		_send_frame({"ok": false, "error": "invalid_json"}, [])
		return
	var req: Dictionary = parsed
	var op: String = str(req.get("op", ""))

	if op == "ping" or op == "get_engine_info":
		_send_frame({
			"ok": true,
			"godot_version": Engine.get_version_info().get("string", "unknown"),
			"physics_engine": str(ProjectSettings.get_setting("physics/3d/physics_engine", "unknown")),
			"rendering_method": str(ProjectSettings.get_setting("rendering/renderer/rendering_method", "unknown")),
			"rendering_device": RenderingServer.get_video_adapter_name(),
			"available_cams": _viewports.keys(),
			"sync_nodes_count": _sync_nodes.size(),
			"jolt_state": _get_jolt_state(),
		}, [])
	elif op == "configure_scene":
		_apply_lighting(float(req.get("light_scale", 1.0)), str(req.get("lighting_preset", "daylight")))
		_reset_jolt_zone()
		if req.has("poses"):
			_apply_poses(req["poses"])
		var cams: Array = req.get("cams", [])
		if cams.size() > 0:
			_trigger_cams(cams)
			_pending_req = {"cams": cams}
			_pending_wait_frames = 2
		else:
			_send_frame({"ok": true, "cams": [], "jolt_state": _get_jolt_state()}, [])
	elif op == "sync_and_render":
		if req.has("poses"):
			_apply_poses(req["poses"])
		var cams: Array = req.get("cams", [])
		if cams.size() > 0:
			_trigger_cams(cams)
			_pending_req = {"cams": cams}
			_pending_wait_frames = 2
		else:
			_send_frame({"ok": true, "cams": [], "jolt_state": _get_jolt_state()}, [])
	elif op == "shutdown":
		_send_frame({"ok": true, "shutdown": true}, [])
		get_tree().quit(0)
	else:
		_send_frame({"ok": false, "error": "unknown_op:" + op}, [])
