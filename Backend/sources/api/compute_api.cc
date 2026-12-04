#include "compute_api.hh"

#include "API.hh"

namespace holovibes::api
{

#pragma region Compute

ApiCode ComputeApi::stop() const
{
    if (get_is_computation_stopped())
        return ApiCode::NOT_STARTED;

    if (!api_->global_pp.get_convo_matrix().empty())
        api_->global_pp.enable_convolution("");

    api_->information.stop_benchmark();
    Holovibes::instance().stop_compute();
    set_is_computation_stopped(true);
    Holovibes::instance().stop_frame_read();

    // The pipe releases its view buffers during shutdown, even if the input has stopped sending frames.
    if (api_->view.get_cuts_view_enabled())
    {
        api_->window_pp.set_enabled(false, WindowKind::YZview);
        api_->window_pp.set_enabled(false, WindowKind::XZview);
        UPDATE_SETTING(CutsViewEnabled, false);

        const auto record_mode = api_->record.get_record_mode();
        if (record_mode == RecordMode::CUTS_XZ || record_mode == RecordMode::CUTS_YZ)
            UPDATE_SETTING(RecordMode, RecordMode::HOLOGRAM);
    }
    api_->view.set_filter2d_view_enabled(false);
    UPDATE_SETTING(LensViewEnabled, false);
    UPDATE_SETTING(RawViewEnabled, false);

    return ApiCode::OK;
}

ApiCode ComputeApi::start() const
{
    if (api_->input.get_import_type() == ImportType::None)
        return ApiCode::NO_IN_DATA;

    if (api_->transform.get_time_transformation() == TimeTransformation::LSCI &&
        get_compute_mode() == Computation::Hologram)
    {
        const auto depth = api_->input.get_input_fd().depth;
        if (GET_SETTING(DataType) == RecordedDataType::MOMENTS ||
            (depth != camera::PixelDepth::Bits8 && depth != camera::PixelDepth::Bits16 &&
             depth != camera::PixelDepth::Bits32))
        {
            LOG_ERROR("LSCI requires single-channel camera frames (8-bit, 16-bit, or float32)");
            return ApiCode::WRONG_IMG_TYPE;
        }
    }

    // Stop any computation currently running and file reading
    stop();

    api_->transform.normalize_lsci_settings();
    api_->transform.normalize_local_pca_settings();

    // Create the pipe
    Holovibes::instance().start_compute();
    set_is_computation_stopped(false);

    // Add here settings that need to be loaded before the pipe is started (they can't be done before since they needs
    // data inside the pipe).
    api_->transform.check_x_limits();
    api_->transform.check_y_limits();

    if (!api_->global_pp.get_convolution_file_name().empty())
        api_->global_pp.enable_convolution(api_->global_pp.get_convolution_file_name());

    if (api_->filter2d.get_filter2d_enabled() && !api_->filter2d.get_filter_file_name().empty())
        api_->filter2d.enable_filter(api_->filter2d.get_filter_file_name());

    if (api_->global_pp.get_registration_enabled())
        api_->compute.get_compute_pipe()->request(ICS::UpdateRegistrationZone);

    // Start the pipe
    get_compute_pipe()->request(ICS::Start);

    // Start input reading
    if (api_->input.get_import_type() == ImportType::Camera)
        Holovibes::instance().start_camera_frame_read();
    else
        Holovibes::instance().start_file_frame_read();

    // Start benchmark
    api_->information.start_benchmark();

    return ApiCode::OK;
}

#pragma endregion

#pragma region Compute Mode

ApiCode ComputeApi::set_compute_mode(Computation mode) const
{
    if (mode == get_compute_mode())
        return ApiCode::NO_CHANGE;

    if (api_->transform.get_time_transformation() == TimeTransformation::LSCI)
    {
        if (api_->record.is_recording())
            return ApiCode::FAILURE;
        if (mode == Computation::Hologram && api_->input.get_import_type() != ImportType::None)
        {
            const auto depth = api_->input.get_input_fd().depth;
            if (GET_SETTING(DataType) == RecordedDataType::MOMENTS ||
                (depth != camera::PixelDepth::Bits8 && depth != camera::PixelDepth::Bits16 &&
                 depth != camera::PixelDepth::Bits32))
                return ApiCode::WRONG_IMG_TYPE;
        }
    }

    UPDATE_SETTING(ComputeMode, mode);

    if (mode == Computation::Hologram)
    {
        api_->view.change_window(WindowKind::XYview);
        api_->contrast.set_contrast_enabled(true);
        api_->transform.set_time_stride(api_->transform.get_time_stride());
    }
    else
        api_->record.set_record_mode(
            RecordMode::RAW); // Force set record mode to raw because it cannot be anything else

    if (get_is_computation_stopped())
        return ApiCode::OK;

    get_compute_pipe()->request(ICS::OutputBuffer);
    while (get_compute_pipe()->is_requested(ICS::OutputBuffer))
        continue;

    return ApiCode::OK;
}

#pragma endregion

#pragma region Img Type

ApiCode ComputeApi::set_img_type(const ImgType type) const
{
    if (api_->transform.get_time_transformation() == TimeTransformation::LSCI && type != ImgType::Modulus)
        return ApiCode::WRONG_IMG_TYPE;

    if (type == get_img_type())
        return ApiCode::NO_CHANGE;

    if (get_compute_mode() == Computation::Raw)
        return ApiCode::WRONG_COMP_MODE;

    if (get_is_computation_stopped())
    {
        UPDATE_SETTING(ImageType, type);
        return ApiCode::OK;
    }

    try
    {
        bool composite = type == ImgType::Composite || get_img_type() == ImgType::Composite;

        UPDATE_SETTING(ImageType, type);

        // Switching to composite or back from composite needs a recreation of the pipe since buffers size will be *3
        if (composite)
            start();
    }
    catch (const std::runtime_error&) // The pipe is not initialized
    {
        return ApiCode::FAILURE;
    }

    return ApiCode::OK;
}

#pragma endregion

} // namespace holovibes::api
